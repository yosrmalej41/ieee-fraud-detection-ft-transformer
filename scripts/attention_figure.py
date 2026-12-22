"""Interpretability: average [CLS] attention per feature token, frauds vs legitimate (holdout sample).

    python scripts/attention_figure.py [run_name]
"""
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

from fraud.data import load_split
from fraud.inference import FraudScorer

run = sys.argv[1] if len(sys.argv) > 1 else "ft_pretrained"
scorer = FraudScorer(ROOT / "outputs" / "runs" / run)
hold = load_split(ROOT / "data" / "processed", "holdout")
rng = np.random.default_rng(42)
idx = {1: rng.choice(np.flatnonzero(hold["y"] == 1), 1500, replace=False),
       0: rng.choice(np.flatnonzero(hold["y"] == 0), 1500, replace=False)}

att = {}
for lab, ii in idx.items():
    a = []
    for s in np.array_split(ii, 6):
        with torch.no_grad():
            a.append(scorer.model.cls_attention(torch.from_numpy(hold["X_num"][s]),
                                                torch.from_numpy(hold["M_num"][s].astype(np.float32)),
                                                torch.from_numpy(hold["X_cat"][s].astype(np.int64))).numpy())
    att[lab] = np.concatenate(a).mean(0)

df = pd.DataFrame({"fraud": att[1], "legit": att[0]}, index=scorer.token_names)
df["diff"] = df["fraud"] - df["legit"]
df.sort_values("fraud", ascending=False).to_csv(ROOT / "reports" / f"attention_{run}.csv")

def short(n):
    return n if len(n) <= 46 else n[:44] + "…"

top = df.sort_values("fraud", ascending=False).head(15)[::-1]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
y = np.arange(len(top))
axes[0].barh(y - 0.2, top["fraud"], 0.4, color="#c0504d", label="fraud")
axes[0].barh(y + 0.2, top["legit"], 0.4, color="#7f9cc0", label="legitimate")
axes[0].set_yticks(y, [short(n) for n in top.index], fontsize=8)
axes[0].set_title("Top-15 tokens by [CLS] attention (fraud)", loc="left"); axes[0].legend(frameon=False, fontsize=8)
d = pd.concat([df.sort_values("diff").head(7), df.sort_values("diff").tail(8)])
axes[1].barh(range(len(d)), d["diff"], color=np.where(d["diff"] > 0, "#c0504d", "#7f9cc0"))
axes[1].set_yticks(range(len(d)), [short(n) for n in d.index], fontsize=8)
axes[1].axvline(0, color="k", lw=0.6)
axes[1].set_title("Attention shift: fraud − legitimate", loc="left")
fig.suptitle(f"Where the Transformer looks ({run}, 1,500 holdout frauds vs 1,500 legitimate)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(ROOT / "reports" / "figures" / "16_attention.png", bbox_inches="tight")
print(df.sort_values("diff", ascending=False).head(8).round(4).to_string())
