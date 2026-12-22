"""Figures + tables for the final report, from the runs in outputs/runs.

    python scripts/make_report_figures.py

Holdout metrics are read from each run's metrics.json (computed on Kaggle). For ROC/PR curves, predictions are
recomputed locally on data/processed/holdout.npz (row order of same-second transactions differs between machines,
so the Kaggle prediction files cannot be aligned with local labels row by row).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from fraud.data import load_split
from fraud.models import build_model

RUNS, FIG = ROOT / "outputs" / "runs", ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

LABELS = {"mlp_full": "Embedding MLP", "ft_full": "FT-Transformer (run 1)",
          "ft_scratch": "FT-Transformer, scratch", "ft_pretrained": "FT-Transformer, pre-trained",
          "ft_scratch_10pct": "FT scratch (10% labels)", "ft_pretrained_10pct": "FT pre-trained (10% labels)"}


def history(run):
    return pd.read_json(RUNS / run / "history.jsonl", lines=True)


# ------------------------------------------------------------------ 1. results table (all models)
rows = [{"model": "Majority class", "group": "baseline", "roc_auc": 0.5000, "pr_auc": 0.0348, "recall@1%fpr": 0.0,
         "precision": 0.0, "recall": 0.0, "f1": 0.0},
        {"model": "Logistic regression", "group": "baseline", "roc_auc": 0.8632, "pr_auc": 0.4340, "recall@1%fpr": np.nan,
         "precision": 0.4712, "recall": 0.4009, "f1": 0.4332},
        {"model": "LightGBM", "group": "baseline", "roc_auc": 0.9069, "pr_auc": 0.5583, "recall@1%fpr": np.nan,
         "precision": 0.6058, "recall": 0.5024, "f1": 0.5493}]
for run, label in LABELS.items():
    m = json.loads((RUNS / run / "metrics.json").read_text())
    rows.append({"model": label, "group": "deep", **m["holdout"],
                 **{k: m["holdout_at_threshold"][k] for k in ("precision", "recall", "f1")}})
res = pd.DataFrame(rows).set_index("model")
res.round(4).to_csv(ROOT / "reports" / "final_results.csv")
print(res.round(3).to_string())

# ------------------------------------------------------------------ 2. comparison bar chart
main = ["Logistic regression", "LightGBM", "Embedding MLP", "FT-Transformer, scratch", "FT-Transformer, pre-trained"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, metric, title in zip(axes, ["roc_auc", "pr_auc", "f1"], ["ROC-AUC", "PR-AUC", "F1 (valid-tuned threshold)"]):
    v = res.loc[main, metric]
    colors = ["#9aa5b1", "#9aa5b1", "#7f9cc0", "#e0a458", "#c0504d"]
    ax.barh(main, v, color=colors)
    for i, x in enumerate(v):
        ax.text(x, i, f" {x:.3f}", va="center", fontsize=9)
    ax.set_title(title); ax.set_xlim(v.min() * 0.85 if metric != "roc_auc" else 0.8, v.max() * 1.12 if metric != "roc_auc" else 0.93)
    if ax is not axes[0]:
        ax.set_yticklabels([])
fig.suptitle("Holdout performance (most recent 15% of transactions)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(FIG / "11_final_comparison.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ 3. pre-training ablation (100% vs 10% labels)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, metric, title in zip(axes, ["roc_auc", "pr_auc", "recall@1%fpr"], ["ROC-AUC", "PR-AUC", "Recall at 1% FPR"]):
    sc = [res.loc["FT scratch (10% labels)", metric], res.loc["FT-Transformer, scratch", metric]]
    pt = [res.loc["FT pre-trained (10% labels)", metric], res.loc["FT-Transformer, pre-trained", metric]]
    x = np.arange(2); w = 0.36
    b1 = ax.bar(x - w / 2, sc, w, label="random init", color="#e0a458")
    b2 = ax.bar(x + w / 2, pt, w, label="pre-trained (MFM)", color="#c0504d")
    ax.bar_label(b1, fmt="%.3f", fontsize=8); ax.bar_label(b2, fmt="%.3f", fontsize=8)
    ax.set_xticks(x, ["10% labels", "100% labels"]); ax.set_title(title)
    lo = min(sc + pt); ax.set_ylim(lo * 0.85, max(sc + pt) * 1.08)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Effect of self-supervised pre-training (holdout)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(FIG / "12_pretraining_ablation.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ 4. training curves (over-fitting diagnosis)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for run, c in [("ft_full", "#7f9cc0"), ("ft_scratch", "#e0a458"), ("ft_pretrained", "#c0504d")]:
    h = history(run)
    axes[0].plot(h.epoch, h.train_loss, "o-", color=c, label=LABELS[run], ms=3)
    axes[1].plot(h.epoch, h.valid_roc_auc, "o-", color=c, label=LABELS[run], ms=3)
axes[0].set(title="Training loss", xlabel="epoch"); axes[1].set(title="Validation ROC-AUC", xlabel="epoch")
axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "13_training_curves.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ 5. pre-training loss
h = history("pretrain_mfm")
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for col, lab in [("loss", "total"), ("cat_ce", "categorical CE"), ("num_mse", "numeric MSE"), ("miss_bce", "missing-flag BCE")]:
    ax.plot(h.epoch, h[col], "o-", ms=3, label=lab)
ax.set(title="Masked Feature Modeling: reconstruction losses", xlabel="epoch")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "14_pretraining_loss.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ 6. ROC / PR curves (local predictions)
if "--no-curves" not in sys.argv:
    hold = load_split(ROOT / "data" / "processed", "holdout")
    y = hold["y"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for run, c in [("mlp_full", "#7f9cc0"), ("ft_scratch", "#e0a458"), ("ft_pretrained", "#c0504d")]:
        cache = RUNS / run / "predictions_local.npy"
        if cache.exists():
            p = np.load(cache)
        else:
            ck = torch.load(RUNS / run / "model.pt", map_location="cpu", weights_only=False)
            m = build_model(ck["model"], ck["meta"], **ck["model_kw"]).eval(); m.load_state_dict(ck["state_dict"])
            ps = []
            with torch.no_grad():
                for i in range(0, len(y), 2048):
                    s = slice(i, i + 2048)
                    ps.append(torch.sigmoid(m(torch.from_numpy(hold["X_num"][s]),
                                              torch.from_numpy(hold["M_num"][s].astype(np.float32)),
                                              torch.from_numpy(hold["X_cat"][s].astype(np.int64)))).numpy())
            p = np.concatenate(ps); np.save(cache, p)
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, color=c, label=f"{LABELS[run]} ({roc_auc_score(y, p):.3f})")
        axes[1].plot(rc, pr, color=c, label=f"{LABELS[run]} ({average_precision_score(y, p):.3f})")
        print(run, "local holdout ROC-AUC", round(roc_auc_score(y, p), 4))
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.7); axes[0].set(title="ROC – holdout", xlabel="FPR", ylabel="TPR")
    axes[1].axhline(y.mean(), color="k", ls="--", lw=0.7)
    axes[1].set(title="Precision–Recall – holdout", xlabel="recall", ylabel="precision")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "15_roc_pr_deep_models.png", bbox_inches="tight"); plt.close(fig)
print("figures ->", FIG)
