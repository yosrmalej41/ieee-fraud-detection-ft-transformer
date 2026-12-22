"""Build the processed datasets from the raw Kaggle CSVs.

    python -m fraud.preprocess                      # auto-detects local / Kaggle paths
    python -m fraud.preprocess --raw-dir ... --out-dir ... --skip-test

Outputs in --out-dir: {train,valid,holdout,kaggle_test}.npz, meta.json, preprocessor.pkl
Each .npz holds X_num (float32), M_num (uint8 missing mask), X_cat (int32 tokens), TransactionID,
TransactionDT, uid and (labeled splits only) y.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import SPLITS, FraudPreprocessor, add_uid, chronological_split, load_raw, read_table


def _save(out_dir: Path, name: str, arrays: dict, d: pd.DataFrame, labeled: bool):
    payload = dict(arrays, TransactionID=d["TransactionID"].values, TransactionDT=d["TransactionDT"].values,
                   uid=d["uid"].values.astype(str))
    if labeled:
        payload["y"] = d["isFraud"].values.astype(np.int8)
    np.savez(out_dir / f"{name}.npz", **payload)


def build(raw_dir: Path, out_dir: Path, skip_test: bool = False, seed: int = config.SEED, fitted: Path = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[1/5] loading train tables ...", flush=True)
    raw = load_raw(raw_dir, "train")

    if fitted is not None:
        print(f"[2-3/5] using the already-fitted pipeline {fitted} (no refit)", flush=True)
        pre = FraudPreprocessor.load(fitted)
    else:
        print("[2/5] label-free client aggregates (train + unlabeled test period) ...", flush=True)
        test_light = add_uid(read_table(raw_dir / "test_transaction.csv",
                                        usecols=["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "D1"]))
        tr_light = add_uid(raw[["TransactionDT", "TransactionAmt", "card1", "addr1", "D1"]].copy())
        pre = FraudPreprocessor(seed=seed).fit_aggregates(pd.concat([tr_light, test_light], ignore_index=True))
        del tr_light, test_light; gc.collect()

    df = pre.prepare(raw)
    del raw; gc.collect()
    df["split"] = chronological_split(df["TransactionDT"].values)

    if fitted is None:
        print("[3/5] fitting pipeline on the train split ...", flush=True)
        pre.fit(df[df["split"] == "train"])
    print(f"      {len(pre.num_features)} numeric + {len(pre.cat_cols)} categorical features", flush=True)

    print("[4/5] transforming + saving splits ...", flush=True)
    neg = pos = 0
    split_rows = {}
    for name in SPLITS:
        # deterministic order: many transactions share the same second, so break ties by TransactionID
        part = df[df["split"] == name].sort_values(["TransactionDT", "TransactionID"], kind="stable")
        _save(out_dir, name, pre.transform(part), part, labeled=True)
        split_rows[name] = len(part)
        if name == "train":
            pos = int(part["isFraud"].sum()); neg = len(part) - pos
        print(f"      {name:8s} {len(part):7,d} rows  fraud={part['isFraud'].mean():.2%}", flush=True)
    del df; gc.collect()

    meta = dict(pre.meta(), pos_weight=neg / pos, seed=seed, split_rows=split_rows)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    pre.save(out_dir / "preprocessor.pkl")

    if not skip_test:
        print("[5/5] transforming the unlabeled Kaggle test period ...", flush=True)
        test = pre.prepare(load_raw(raw_dir, "test"))
        _save(out_dir, "kaggle_test", pre.transform(test), test, labeled=False)
        del test; gc.collect()
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=config.PROCESSED_DIR)
    ap.add_argument("--skip-test", action="store_true", help="do not process the unlabeled Kaggle test set")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--fitted", type=Path, default=None,
                    help="re-use an existing preprocessor.pkl (transform only), e.g. the one a model was trained with")
    a = ap.parse_args()
    build(a.raw_dir, a.out_dir, a.skip_test, a.seed, a.fitted)


if __name__ == "__main__":
    main()
