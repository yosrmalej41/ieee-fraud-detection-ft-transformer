"""Self-supervised pre-training of the FT-Transformer by Masked Feature Modeling (MFM).

Idea (BERT applied to tables): hide a random 15-30% of the feature tokens of each transaction, replace them by a
learned [MASK] vector, and train the Transformer to reconstruct what was hidden:
  * numeric-group token  -> regress the (scaled) values of its features   (MSE, only on observed values)
                            + predict which of them were missing             (BCE)
  * categorical token    -> classify the original category                  (cross-entropy over its vocabulary)
No fraud label is used, so we can pre-train on the training split **plus the 506k unlabeled Kaggle-test
transactions**. The encoder is then fine-tuned on isFraud with `python -m fraud.train --init-from <pretrain.pt>`.

    python -m fraud.pretrain --epochs 5                       # GPU
    python -m fraud.pretrain --max-rows 20000 --epochs 1 --d 32 --layers 2 --heads 4 --group 8   # CPU smoke test
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .data import load_meta, load_split
from .models import FTTransformer
from .train import lr_lambda, set_seed


class MaskedFeatureModel(nn.Module):
    """FT-Transformer encoder + [MASK] embedding + reconstruction heads."""

    def __init__(self, encoder: FTTransformer, cards):
        super().__init__()
        self.encoder = encoder
        tok = encoder.tokenizer
        d = tok.num_b.shape[1]
        self.n_groups, self.group = tok.n_groups, tok.group
        self.mask_embedding = nn.Parameter(torch.randn(d) * 0.02)
        # numeric group g -> its `group` values and `group` missing-flags
        self.num_value_head = nn.Parameter(torch.randn(self.n_groups, d, self.group) / math.sqrt(d))
        self.num_value_bias = nn.Parameter(torch.zeros(self.n_groups, self.group))
        self.num_miss_head = nn.Parameter(torch.randn(self.n_groups, d, self.group) / math.sqrt(d))
        self.num_miss_bias = nn.Parameter(torch.zeros(self.n_groups, self.group))
        # categorical column j -> logits over its vocabulary
        self.cat_heads = nn.ModuleList(nn.Linear(d, c) for c in cards)

    def forward(self, x_num, m_num, x_cat, mask_ratio: float):
        B = x_num.size(0)
        n_tok = self.n_groups + len(self.cat_heads)
        token_mask = torch.rand(B, n_tok, device=x_num.device) < mask_ratio
        h = self.encoder.encode(x_num, m_num, x_cat, token_mask=token_mask, mask_embedding=self.mask_embedding)
        h = h[:, 1:]                                                      # drop [CLS]
        h_num, h_cat = h[:, :self.n_groups], h[:, self.n_groups:]

        # ---- numeric groups: targets padded like in the tokenizer
        pad = self.encoder.tokenizer.pad
        xv = F.pad(x_num, (0, pad)).view(B, self.n_groups, self.group)
        mv = F.pad(m_num, (0, pad), value=1.0).view(B, self.n_groups, self.group)   # padding counts as "missing"
        real = F.pad(torch.ones_like(m_num), (0, pad)).view(B, self.n_groups, self.group)  # 0 on padding slots
        pred_v = torch.einsum("bgd,gdk->bgk", h_num.float(), self.num_value_head) + self.num_value_bias
        pred_m = torch.einsum("bgd,gdk->bgk", h_num.float(), self.num_miss_head) + self.num_miss_bias
        gmask = token_mask[:, :self.n_groups].unsqueeze(-1).float()
        w_val = gmask * real * (1 - mv)                                   # masked, real, observed values
        w_mis = gmask * real
        loss_val = ((pred_v - xv) ** 2 * w_val).sum() / w_val.sum().clamp(min=1)
        loss_mis = (F.binary_cross_entropy_with_logits(pred_m, mv, reduction="none") * w_mis).sum() / w_mis.sum().clamp(min=1)

        # ---- categorical columns
        cmask = token_mask[:, self.n_groups:]
        ce, n_ce = h_num.new_zeros((), dtype=torch.float32), 0
        for j, head in enumerate(self.cat_heads):
            rows = cmask[:, j]
            if rows.any():
                ce = ce + F.cross_entropy(head(h_cat[rows, j].float()), x_cat[rows, j], reduction="sum")
                n_ce += int(rows.sum())
        loss_cat = ce / max(n_ce, 1)
        return loss_val + loss_mis + loss_cat, {"num_mse": loss_val.item(), "miss_bce": loss_mis.item(),
                                                "cat_ce": loss_cat.item()}


def _load_unlabeled(data_dir, use_test: bool, max_rows, seed):
    parts = [load_split(data_dir, "train")]
    if use_test and (Path(data_dir) / "kaggle_test.npz").exists():
        parts.append(load_split(data_dir, "kaggle_test"))
    X_num = np.concatenate([p["X_num"] for p in parts])
    M_num = np.concatenate([p["M_num"] for p in parts])
    X_cat = np.concatenate([p["X_cat"] for p in parts])
    if max_rows and max_rows < len(X_num):
        idx = np.sort(np.random.default_rng(seed).choice(len(X_num), max_rows, replace=False))
        X_num, M_num, X_cat = X_num[idx], M_num[idx], X_cat[idx]
    return X_num, M_num, X_cat, [p.get("y") is not None for p in parts]


def pretrain(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    meta = load_meta(args.data_dir)
    out_dir = args.out_dir / (args.run_name or f"pretrain_{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                     for k, v in vars(args).items()}, indent=1))

    X_num, M_num, X_cat, _ = _load_unlabeled(args.data_dir, not args.no_test, args.max_rows, args.seed)
    X_num, M_num = torch.from_numpy(X_num).to(device), torch.from_numpy(M_num).to(device)
    X_cat = torch.from_numpy(X_cat.astype(np.int64)).to(device)
    n = len(X_num)

    model_kw = {"d": args.d, "n_layers": args.layers, "n_heads": args.heads, "dropout": args.dropout,
                "attn_dropout": args.dropout, "group": args.group, "ffn_mult": args.ffn_mult}
    encoder = FTTransformer(len(meta["num_features"]), meta["cat_cardinalities"], **model_kw)
    model = MaskedFeatureModel(encoder, meta["cat_cardinalities"]).to(device)
    print(f"device={device} amp={amp} | pre-training on {n:,} unlabeled rows | "
          f"encoder {sum(p.numel() for p in encoder.parameters()):,} params | mask ratio {args.mask_ratio}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(n / args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(int(0.05 * steps), steps))
    scaler = torch.amp.GradScaler(enabled=amp)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot, parts, k = time.time(), 0.0, {"num_mse": 0, "miss_bce": 0, "cat_ce": 0}, 0
        for idx in torch.randperm(n, device=device).split(args.bs):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss, comp = model(X_num[idx], M_num[idx].float(), X_cat[idx], args.mask_ratio)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); k += 1
            for key in parts:
                parts[key] += comp[key]
        rec = {"epoch": epoch, "loss": tot / k, **{key: v / k for key, v in parts.items()}, "sec": time.time() - t0}
        with open(out_dir / "history.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch} | loss {rec['loss']:.4f} (num MSE {rec['num_mse']:.4f}, missing BCE "
              f"{rec['miss_bce']:.4f}, cat CE {rec['cat_ce']:.4f}) | {rec['sec']:.0f}s", flush=True)
        torch.save({"encoder_state_dict": encoder.state_dict(), "model_kw": model_kw, "meta": meta,
                    "epoch": epoch}, out_dir / "pretrain.pt")
    print(f"saved {out_dir / 'pretrain.pt'}  ->  fine-tune with: python -m fraud.train --model ft "
          f"--init-from {out_dir / 'pretrain.pt'}")
    return out_dir / "pretrain.pt"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    ap.add_argument("--out-dir", type=Path, default=config.RUNS_DIR)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--mask-ratio", type=float, default=0.25)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn-mult", type=int, default=2)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--no-test", action="store_true", help="do not use the unlabeled Kaggle-test rows")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    pretrain(parse_args())
