"""Inference: raw transaction rows -> fraud probability + [CLS] attention per feature token.

Used by the Gradio demo (app.py). A trained run directory (from fraud.train) holds model.pt and metrics.json;
the fitted FraudPreprocessor (preprocessor.pkl) turns raw rows into model inputs exactly as during training.

    python -m fraud.inference --build-demo-sample      # writes data/demo/demo_transactions.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config
from .data import FraudPreprocessor, chronological_split, load_raw
from .models import build_model


def find_run(runs_dir=config.RUNS_DIR, prefer=("ft_pretrained", "ft_full")) -> Path:
    """Best available FT run: a preferred name if present, else the most recent FT run with a checkpoint."""
    runs_dir = Path(runs_dir)
    for name in prefer:
        if (runs_dir / name / "model.pt").exists():
            return runs_dir / name
    cands = [p.parent for p in runs_dir.glob("*/model.pt")
             if torch.load(p, map_location="cpu", weights_only=False).get("model") == "ft"]
    if not cands:
        raise FileNotFoundError(f"no trained FT-Transformer run in {runs_dir}")
    return max(cands, key=lambda p: (p / "model.pt").stat().st_mtime)


class FraudScorer:
    def __init__(self, run_dir, preprocessor_path=None, device="cpu"):
        self.run_dir = Path(run_dir)
        ckpt = torch.load(self.run_dir / "model.pt", map_location=device, weights_only=False)
        self.meta = ckpt["meta"]
        self.model = build_model(ckpt["model"], self.meta, **ckpt["model_kw"]).to(device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.device = device
        metrics_path = self.run_dir / "metrics.json"
        self.metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        self.threshold = float(self.metrics.get("threshold", 0.5))
        # the preprocessor must be the one the model was trained with (token ids): prefer the copy in the run dir
        if preprocessor_path is None:
            own = self.run_dir / "preprocessor.pkl"
            preprocessor_path = own if own.exists() else config.PROCESSED_DIR / "preprocessor.pkl"
        self.pre = FraudPreprocessor.load(preprocessor_path)
        self.token_names = self._token_names()

    def _token_names(self):
        tok = self.model.tokenizer
        nums = self.meta["num_features"]
        groups = [", ".join(nums[g * tok.group:(g + 1) * tok.group]) for g in range(tok.n_groups)]
        return [f"[num] {g}" for g in groups] + [f"[cat] {c}" for c in self.meta["cat_features"]]

    @torch.no_grad()
    def score(self, raw_rows: pd.DataFrame):
        """raw_rows: merged transaction+identity rows (as in the Kaggle CSVs). Returns (probabilities, attention)."""
        arr = self.pre.transform(self.pre.prepare(raw_rows))
        xn = torch.from_numpy(arr["X_num"]).to(self.device)
        mn = torch.from_numpy(arr["M_num"].astype(np.float32)).to(self.device)
        xc = torch.from_numpy(arr["X_cat"].astype(np.int64)).to(self.device)
        prob = torch.sigmoid(self.model(xn, mn, xc)).cpu().numpy()
        attn = self.model.cls_attention(xn, mn, xc).cpu().numpy()
        return prob, attn


def build_demo_sample(raw_dir=config.RAW_DIR, out_path=config.WORK_DIR / "data" / "demo" / "demo_transactions.parquet",
                      n_fraud=150, n_legit=350, seed=config.SEED) -> Path:
    """Keep a few hundred raw *holdout* transactions (never seen in training) for the live demo."""
    raw = load_raw(raw_dir, "train")
    hold = raw[chronological_split(raw["TransactionDT"].values) == "holdout"]
    sample = pd.concat([hold[hold["isFraud"] == 1].sample(n_fraud, random_state=seed),
                        hold[hold["isFraud"] == 0].sample(n_legit, random_state=seed)]).sort_values("TransactionDT")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(out_path, index=False)
    print(f"saved {len(sample)} holdout transactions ({n_fraud} fraud) -> {out_path}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-demo-sample", action="store_true")
    if ap.parse_args().build_demo_sample:
        build_demo_sample()
