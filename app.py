"""Gradio demo – CS495 E-commerce fraud detection with a from-scratch FT-Transformer.

    python app.py                       # uses the best run in outputs/runs (ft_pretrained > ft_full > latest)
    python app.py --run outputs/runs/ft_full

Pick a real transaction from the holdout period (never seen during training), optionally edit a few fields
("what-if"), and the model returns the fraud probability, the decision at the validation-tuned threshold, and the
feature tokens the [CLS] token attended to most.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud import config
from fraud.inference import FraudScorer, find_run

ap = argparse.ArgumentParser()
ap.add_argument("--run", type=Path, default=None)
ap.add_argument("--demo-data", type=Path, default=ROOT / "data" / "demo" / "demo_transactions.parquet")
ap.add_argument("--share", action="store_true", help="public gradio.live link")
args = ap.parse_args()

run_dir = args.run or find_run()
scorer = FraudScorer(run_dir)
demo = pd.read_parquet(args.demo_data)
rng = np.random.default_rng()

SHOWN = ["TransactionID", "isFraud", "TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain",
         "R_emaildomain", "DeviceType", "DeviceInfo", "id_30", "id_31", "addr1", "dist1"]
PRODUCTS = sorted(demo["ProductCD"].dropna().unique().tolist())
CARD4 = sorted(demo["card4"].dropna().unique().tolist())
CARD6 = sorted(demo["card6"].dropna().unique().tolist())
EMAILS = demo["P_emaildomain"].value_counts().index.tolist()
EMAILS += [e for e in ("protonmail.com", "mail.com") if e not in EMAILS]
DEVICES = ["desktop", "mobile"]

# Fraud rate per value on the 590,540 labeled training transactions (overall rate: 3.5%).
WHAT_IF_GUIDE = """
**How each field relates to fraud** (fraud rate per value, all 590,540 labeled transactions; average = **3.5%**)

| Field | Riskier values ⬆ | Safer values ⬇ | Why (plausible reason) |
|---|---|---|---|
| **TransactionAmt** | < 20 \\$: **7.7%** · 500–1000 \\$: 5.3% | 50–200 \\$: ~3% · > 1000 \\$: 2.5% | fraudsters **test** a stolen card with a tiny purchase first |
| **ProductCD** | **C: 11.7%** · S: 5.9% · H: 4.8% | **W: 2.0%** (74% of payments) | codes are anonymized; C is simply much riskier |
| **card4** | **discover: 7.7%** | visa 3.5% · mastercard 3.4% · amex 2.9% | weak effect, except the rare discover cards |
| **card6** | **credit: 6.7%** | **debit: 2.4%** | credit cards have higher limits: more attractive to thieves |
| **P_emaildomain** | **protonmail.com: 41%** · mail.com: 19% · outlook.com: 9.5% | att.net 0.7% · verizon.net 0.8% · yahoo/aol 2.3% | free anonymous e-mails are easy to create in bulk; ISP e-mails are tied to a real subscriber |
| **DeviceType** | **mobile: 10.2%** · desktop: 6.5% | **unknown: 2.1%** | device info is collected mostly for riskier checkouts, so *missing* is itself a signal |

⚠️ These are **tendencies, not rules**. The model **combines** ~300 features (and relies most on the anonymized C counters,
which are not editable here), so changing one field moves the score only a little, and sometimes in an unexpected direction.
"""


def _none(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def _fields(r):
    return (int(r.TransactionID), round(float(r.TransactionAmt), 2), _none(r.ProductCD), _none(r.card4),
            _none(r.card6), _none(r.P_emaildomain), _none(r.DeviceType))


def pick(kind):
    pool = demo if kind == "Random" else demo[demo["isFraud"] == (1 if kind == "Random fraud" else 0)]
    return _fields(pool.iloc[int(rng.integers(len(pool)))])


def load_id(tid):
    """Type a TransactionID + Enter: load that exact transaction (its own fields, no edits)."""
    rows = demo[demo["TransactionID"] == int(tid or 0)]
    if rows.empty:
        raise gr.Error(f"TransactionID {tid} is not in the demo sample")
    return _fields(rows.iloc[0])


def analyze(tid, amt, product, card4, card6, email, device):
    rows = demo[demo["TransactionID"] == int(tid)]
    if rows.empty:
        raise gr.Error(f"TransactionID {tid} is not in the demo sample")
    row = rows.copy()
    edits = {"TransactionAmt": amt, "ProductCD": product, "card4": card4, "card6": card6,
             "P_emaildomain": email, "DeviceType": device}
    for col, val in edits.items():
        row[col] = np.nan if val in (None, "") else val
    row["TransactionAmt"] = row["TransactionAmt"].astype("float32")

    prob, attn = scorer.score(row)
    p, a = float(prob[0]), attn[0]
    flagged = p >= scorer.threshold
    truth = int(rows["isFraud"].iloc[0])
    verdict = (f"## {'🚫 FRAUD' if flagged else '✅ LEGITIMATE'}\n"
               f"**P(fraud) = {p:.3f}** (decision threshold {scorer.threshold:.3f}, tuned on validation)\n\n"
               f"Ground truth label: **{'fraud' if truth else 'legitimate'}**"
               f"{'  ✔ correct' if flagged == bool(truth) else '  ✘ wrong'}")
    changed = [col for col, val in edits.items()
               if (abs(float(rows[col].iloc[0]) - float(val or 0)) >= 0.01 if col == "TransactionAmt"
                   else str(_none(rows[col].iloc[0])) != str(_none(val)))]
    if changed:
        p0 = float(scorer.score(rows.copy())[0][0])
        arrow = "⬆" if p > p0 else "⬇" if p < p0 else "="
        verdict += (f"\n\n**What-if** – you changed: {', '.join(changed)}  \n"
                    f"original P(fraud) = {p0:.3f} → now **{p:.3f}** {arrow} ({p - p0:+.3f})"
                    f"{'  · the decision changed!' if (p0 >= scorer.threshold) != flagged else ''}")

    top = np.argsort(a)[::-1][:12][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    labels = [n if len(n) <= 42 else n[:40] + "…" for n in (scorer.token_names[i] for i in top)]
    ax.barh(labels, a[top], color="#C44E52" if flagged else "#4C72B0")
    ax.set_xlabel("[CLS] attention weight")
    ax.set_title("Most-attended feature tokens", loc="left")
    fig.tight_layout()

    details = row[SHOWN].T.reset_index()
    details.columns = ["field", "value"]
    details["value"] = details["value"].astype(str)
    return {"fraud": p, "legitimate": 1 - p}, verdict, fig, details


with gr.Blocks(title="Fraud detection – FT-Transformer") as ui:
    hm = scorer.metrics.get("holdout", {})
    gr.Markdown(f"# 💳 E-commerce fraud detection – FT-Transformer (from scratch)\n"
                f"Model run: `{run_dir.name}` · holdout ROC-AUC **{hm.get('roc_auc', float('nan')):.3f}** · "
                f"PR-AUC **{hm.get('pr_auc', float('nan')):.3f}** · transactions below come from the holdout period "
                f"(never seen in training).")
    with gr.Row():
        with gr.Column(scale=1):
            kind = gr.Radio(["Random fraud", "Random legitimate", "Random"], value="Random fraud", label="Pick a transaction")
            pick_btn = gr.Button("🎲 Pick")
            tid = gr.Number(label="TransactionID (or type one and press Enter)", precision=0)
            gr.Markdown("**What-if: edit fields and re-score**")
            amt = gr.Number(label="TransactionAmt (USD)")
            product = gr.Dropdown(PRODUCTS, label="ProductCD")
            card4 = gr.Dropdown(CARD4, label="card4 (network)")
            card6 = gr.Dropdown(CARD6, label="card6 (type)")
            email = gr.Dropdown(EMAILS, label="P_emaildomain", allow_custom_value=True)
            device = gr.Dropdown(DEVICES, label="DeviceType")
            go = gr.Button("🔍 Analyze", variant="primary")
            with gr.Accordion("📖 What-if guide: which values are risky?", open=False):
                gr.Markdown(WHAT_IF_GUIDE)
        with gr.Column(scale=2):
            proba = gr.Label(label="Fraud probability", num_top_classes=2)
            verdict = gr.Markdown()
            plot = gr.Plot(label="Attention")
            table = gr.Dataframe(label="Transaction details", wrap=True)
    fields = [tid, amt, product, card4, card6, email, device]
    outs = [proba, verdict, plot, table]
    pick_btn.click(pick, kind, fields).then(analyze, fields, outs)
    tid.submit(load_id, tid, fields).then(analyze, fields, outs)
    go.click(analyze, fields, outs)
    ui.load(pick, kind, fields).then(analyze, fields, outs)

if __name__ == "__main__":
    ui.launch(share=args.share)
