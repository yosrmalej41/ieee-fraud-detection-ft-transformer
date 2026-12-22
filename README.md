# E-Commerce Financial Fraud Detection with a From-Scratch FT-Transformer

**CS495 – Deep Learning · Mediterranean Institute of Technology (MedTech) · Fall 2026**

Team: Mohamed Ben Haj Salah · Khalil Ben Omrane · Eya Ben Ammar · Yosr Maalej
Instructors: Prof. Hichem Kallel · Mr. Mohamed Iheb Hergli

We estimate the probability that an online card transaction is fraudulent, using the
[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset
(590,540 labeled transactions, 3.5% fraud). The core model is an **FT-Transformer** (Feature-Tokenizer
Transformer) that we implemented from scratch in PyTorch. We pre-train it with **Masked Feature Modeling**
on labeled and unlabeled rows, then fine-tune it for fraud detection. We compare it with logistic
regression, LightGBM and an embedding MLP. A **Gradio demo** scores real transactions and lets you try
"what-if" edits.

## Results (holdout = last 15% of the timeline, never seen in training)

| Model | ROC-AUC | PR-AUC | Recall @ 1% FPR | F1 |
|---|---|---|---|---|
| Logistic regression | 0.863 | 0.434 | – | 0.433 |
| **LightGBM** | **0.907** | **0.558** | – | **0.549** |
| Embedding MLP | 0.883 | 0.485 | 0.402 | 0.490 |
| FT-Transformer, from scratch | 0.851 | 0.403 | 0.334 | 0.418 |
| **FT-Transformer, pre-trained (ours)** | 0.860 | 0.468 | 0.417 | 0.471 |
| FT scratch, 10% of labels | 0.829 | 0.286 | 0.232 | 0.303 |
| FT pre-trained, 10% of labels | 0.852 | 0.404 | 0.348 | 0.370 |

- Pre-training improves PR-AUC by **+16%** with all labels and by **+41%** with only 10% of the labels.
  With 10% of the labels, the pre-trained model matches the from-scratch model trained on 100%.
- At the threshold tuned on validation (0.648), the pre-trained model catches **46% of frauds** with
  **1.8% false alarms**, in about 93 ms per transaction on a CPU.
- LightGBM is still the strongest model on this tabular data.

Full table: [reports/final_results.csv](reports/final_results.csv). Figures: [reports/figures/](reports/figures/).

## Method in short

1. **Leakage-free preprocessing.** Chronological 70 / 15 / 15 split. Everything is fitted on the train
   split only: user-ID proxy and aggregates, pruning of redundant `V` columns, categorical tokenizer
   (0 = missing, 1 = rare), scaling and missing-value masks. The result is 261 numeric and 49 categorical
   features.
2. **FT-Transformer.** Every feature becomes a 64-d token: numeric features are grouped 4 per token and
   categorical features use embeddings. The 116 tokens plus a `[CLS]` token go through 3 pre-norm
   Transformer blocks with 8 heads (403k parameters). The `[CLS]` output gives P(fraud).
3. **Masked Feature Modeling.** We hide 25% of the tokens and the model learns to reconstruct them on
   about 920k rows, 506k of them unlabeled. Then we fine-tune with a weighted BCE loss
   (`pos_weight` = √27 ≈ 5.2).
4. **Evaluation.** Metrics are ROC-AUC, PR-AUC, recall at 1% FPR, and F1 at the F1-optimal threshold
   chosen on validation. `[CLS]` attention maps help interpret the model.

## Repository layout

```
app.py                      Gradio demo (scoring + what-if + attention plot)
requirements.txt
src/fraud/
  config.py                 paths (auto-detects local vs Kaggle)
  data.py                   loading, feature engineering, FraudPreprocessor (fit on train only)
  preprocess.py             CLI: raw CSVs -> data/processed/*.npz + preprocessor.pkl
  models.py                 EmbeddingMLP, FeatureTokenizer, TransformerBlock, FTTransformer
  pretrain.py               CLI: Masked Feature Modeling pre-training
  train.py                  CLI: supervised training / fine-tuning (AMP, warm-up + cosine LR, early stopping)
  metrics.py                ROC-AUC, PR-AUC, recall@1%FPR, F1-optimal threshold
  inference.py              FraudScorer (raw transaction -> probability + attention), demo-sample builder
scripts/
  make_report_figures.py    figures of the final report
  attention_figure.py       [CLS] attention figure
  package_report.py         zips the LaTeX report + figures for Overleaf
notebooks/
  Deliverable2_Dataset_Preprocessing.ipynb   EDA, preprocessing pipeline, first baselines
  Kaggle_Pretrain.ipynb                      MFM pre-training on a Kaggle GPU
  Kaggle_Train.ipynb                         fine-tuning / training runs on a Kaggle GPU
  Final_Results_and_Inference.ipynb          final results, ablation, attention, inference examples
outputs/runs/<run>/         config.json, history.jsonl, metrics.json, model weights for each run
data/demo/                  500 holdout transactions (150 fraud + 350 legitimate) for the demo
reports/                    result tables, figures, LaTeX report (reports/report/main.tex)
```

## Quick start: run the demo (no Kaggle data needed)

The trained model, its preprocessor and the demo sample are included in the repository.

```bash
pip install -r requirements.txt
python app.py                                   # then open http://127.0.0.1:7860
python app.py --run outputs/runs/ft_full        # use another run
```

1. Pick a random fraud or legitimate transaction, or type a `TransactionID` and press Enter. The app
   shows P(fraud), the decision at threshold 0.648, the true label and the most-attended features.
2. **What-if:** change the amount, product, card, e-mail domain or device type, then click **Analyze**.
   The app shows how the probability moves. Try e-mail `protonmail.com`, product `C` or a credit card.

Example IDs: `3494175` (fraud, caught at 0.99), `3550665` (legitimate, 0.004),
`3553824` (legitimate; set the e-mail to `protonmail.com` to cross the threshold).

## Reproduce from scratch

1. Download the data (`kaggle competitions download -c ieee-fraud-detection`) and put the CSV files in
   the project root.
2. Run the pipeline:

```bash
export PYTHONPATH=src                 # PowerShell: $env:PYTHONPATH="src"
python -m fraud.preprocess            # ~6 min, writes data/processed/
python -m fraud.train --model mlp --epochs 8 --bs 2048 --lr 1e-3 --dropout 0.3
python -m fraud.train --model ft --max-train-rows 20000 --epochs 1      # quick CPU smoke test
```

Full training needs a GPU. On Kaggle, add the competition data as an input, enable the GPU, give the
notebook the code (upload `src/` as a Kaggle dataset, or set `REPO_URL` to this repository in
`Kaggle_Train`), and run all cells:

- `notebooks/Kaggle_Train.ipynb` trains the first runs (`mlp_full`, `ft_full`).
- `notebooks/Kaggle_Pretrain.ipynb` runs MFM pre-training (`pretrain_mfm`) and the 4 ablation runs:
  scratch or pre-trained, with 100% or 10% of the labels. The main commands are:

```bash
python -m fraud.pretrain --epochs 8
python -m fraud.train --model ft --epochs 12 --lr 3e-4 --wd 1e-4 --dropout 0.2 --patience 4 \
    --init-from outputs/runs/pretrain_mfm/pretrain.pt --run-name ft_pretrained
# 10% of labels: add --max-train-rows 41000 (runs ft_scratch_10pct / ft_pretrained_10pct)
```

After that, `notebooks/Final_Results_and_Inference.ipynb` rebuilds all results and figures.
