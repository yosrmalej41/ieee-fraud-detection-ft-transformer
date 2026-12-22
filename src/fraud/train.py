"""Train a model on the processed datasets.

    python -m fraud.train --model ft --epochs 30                 # full FT-Transformer (GPU recommended)
    python -m fraud.train --model mlp --epochs 8
    python -m fraud.train --model ft --max-train-rows 20000 --epochs 1   # quick CPU smoke test

Each run writes outputs/runs/<run-name>/: config.json, history.jsonl, model.pt (best epoch), metrics.json,
predictions.npz (valid + holdout probabilities).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .data import load_meta, load_split
from .metrics import full_report, scores
from .models import build_model


# ------------------------------------------------------------------------------------------ utils
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def to_device(split: dict, device, rows=None):
    sl = slice(None) if rows is None else rows
    return {"x_num": torch.from_numpy(np.ascontiguousarray(split["X_num"][sl])).to(device),
            "m_num": torch.from_numpy(split["M_num"][sl]).to(device),            # uint8, cast per batch
            "x_cat": torch.from_numpy(split["X_cat"][sl].astype(np.int64)).to(device),
            "y": torch.from_numpy(split["y"][sl].astype(np.float32)).to(device)}


def batches(t: dict, bs: int, shuffle=False):
    """Mini-batches by slicing whole tensors (much faster than a DataLoader for in-memory tabular data)."""
    n = len(t["y"])
    order = torch.randperm(n, device=t["y"].device) if shuffle else None
    for i in range(0, n, bs):
        idx = order[i:i + bs] if shuffle else slice(i, i + bs)
        yield t["x_num"][idx], t["m_num"][idx].float(), t["x_cat"][idx], t["y"][idx]


class FocalLoss(nn.Module):
    """Binary focal loss (Lin et al., 2017): down-weights easy negatives."""

    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits, y):
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        p_t = torch.exp(-bce)
        a_t = self.alpha * y + (1 - self.alpha) * (1 - y)
        return (a_t * (1 - p_t) ** self.gamma * bce).mean()


def make_loss(kind: str, pos_weight: float, device):
    if kind == "focal":
        return FocalLoss()
    pw = {"auto": pos_weight, "sqrt": math.sqrt(pos_weight), "none": 1.0}[kind]
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device))


def lr_lambda(warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


@torch.no_grad()
def predict(model, t: dict, bs: int, amp: bool) -> np.ndarray:
    model.eval()
    out = []
    for xn, mn, xc, _ in batches(t, bs):
        with torch.autocast(device_type=xn.device.type, dtype=torch.float16, enabled=amp):
            out.append(torch.sigmoid(model(xn, mn, xc).float()))
    return torch.cat(out).cpu().numpy()


# --------------------------------------------------------------------------------------- training
def train(args) -> dict:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    meta = load_meta(args.data_dir)

    run_dir = args.out_dir / (args.run_name or f"{args.model}_{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))

    raw = {s: load_split(args.data_dir, s) for s in ("train", "valid", "holdout")}
    rows = None
    if args.max_train_rows and args.max_train_rows < len(raw["train"]["y"]):
        rows = np.sort(np.random.default_rng(args.seed).choice(len(raw["train"]["y"]), args.max_train_rows, replace=False))
    data = {"train": to_device(raw["train"], device, rows), "valid": to_device(raw["valid"], device),
            "holdout": to_device(raw["holdout"], device)}
    y_valid, y_hold = raw["valid"]["y"], raw["holdout"]["y"]
    del raw

    model_kw = ({"d": args.d, "n_layers": args.layers, "n_heads": args.heads, "dropout": args.dropout,
                 "attn_dropout": args.dropout, "group": args.group, "ffn_mult": args.ffn_mult}
                if args.model == "ft" else {"dropout": args.dropout})
    init = None
    if args.init_from:                       # fine-tuning from a self-supervised pre-trained encoder
        init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        # the architecture must match the pre-trained one; regularization is a fine-tuning choice
        model_kw = {**init["model_kw"], "dropout": args.dropout, "attn_dropout": args.dropout}
    model = build_model(args.model, meta, **model_kw)
    if init is not None:
        missing, unexpected = model.load_state_dict(init["encoder_state_dict"], strict=False)
        print(f"encoder initialized from {args.init_from} (pre-train epoch {init['epoch']}); "
              f"the classification head starts untrained", flush=True)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_tok = 1 + model.tokenizer.n_tokens if args.model == "ft" else None
    print(f"device={device} amp={amp} | {args.model}: {n_params:,} params"
          + (f" | {n_tok} tokens/row" if n_tok else "") + f" | train rows={len(data['train']['y']):,}", flush=True)

    loss_fn = make_loss(args.loss, meta["pos_weight"], device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(data["train"]["y"]) / args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(int(0.05 * args.epochs * steps_per_epoch),
                                                             args.epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler(enabled=amp)

    best, bad_epochs, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for xn, mn, xc, y in batches(data["train"], args.bs, shuffle=True):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = loss_fn(model(xn, mn, xc).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
        p_valid = predict(model, data["valid"], args.eval_bs, amp)
        s = scores(y_valid, p_valid)
        rec = {"epoch": epoch, "train_loss": tot / n, "lr": sched.get_last_lr()[0], "sec": time.time() - t0,
               **{f"valid_{k}": v for k, v in s.items()}}
        history.append(rec)
        with open(run_dir / "history.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        improved = s[args.monitor] > best
        print(f"epoch {epoch:3d} | loss {rec['train_loss']:.4f} | valid ROC-AUC {s['roc_auc']:.4f} "
              f"PR-AUC {s['pr_auc']:.4f} | {rec['sec']:.0f}s" + (" *" if improved else ""), flush=True)
        if improved:
            best, bad_epochs = s[args.monitor], 0
            torch.save({"state_dict": model.state_dict(), "model": args.model, "model_kw": model_kw,
                        "meta": meta, "epoch": epoch}, run_dir / "model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping (no {args.monitor} improvement for {args.patience} epochs)")
                break

    ckpt = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    p_valid = predict(model, data["valid"], args.eval_bs, amp)
    p_hold = predict(model, data["holdout"], args.eval_bs, amp)
    report = dict(full_report(y_valid, p_valid, y_hold, p_hold), best_epoch=ckpt["epoch"], params=n_params,
                  run=run_dir.name)
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=1))
    np.savez(run_dir / "predictions.npz", valid=p_valid, holdout=p_hold)
    print(json.dumps(report, indent=1))
    return report


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["ft", "mlp"], default="ft")
    ap.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    ap.add_argument("--out-dir", type=Path, default=config.RUNS_DIR)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--eval-bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--loss", choices=["auto", "sqrt", "none", "focal"], default="sqrt",
                    help="BCE pos_weight = N-/N+ (auto), its sqrt, 1 (none), or focal loss")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn-mult", type=int, default=2)
    ap.add_argument("--group", type=int, default=4, help="numeric features per token (1 = one token per feature)")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--monitor", choices=["roc_auc", "pr_auc"], default="roc_auc")
    ap.add_argument("--max-train-rows", type=int, default=None)
    ap.add_argument("--init-from", type=Path, default=None,
                    help="pretrain.pt from fraud.pretrain: fine-tune the pre-trained encoder (FT only)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
