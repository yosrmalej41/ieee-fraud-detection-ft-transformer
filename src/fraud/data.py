"""Data loading, feature engineering and the fitted pre-processing pipeline.

Everything that is *fitted* (column selection, vocabularies, frequencies, scaler statistics) is learned on the
training split only and stored in a `FraudPreprocessor`, which can be pickled and re-used at inference time
(e.g. by the Gradio demo).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86400

# Columns stored as strings in the raw CSVs
STR_COLS = (["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
            + [f"M{i}" for i in range(1, 10)]
            + ["id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29", "id_30", "id_31",
               "id_33", "id_34", "id_35", "id_36", "id_37", "id_38", "DeviceType", "DeviceInfo"])

# Candidate features (before pruning)
NUM_BASE = (["TransactionAmt", "dist1", "dist2", "amt_cents", "uid_count", "uid_amt_mean", "uid_amt_std",
             "amt_div_uid_mean", "card1_count"]
            + [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)]
            + [f"id_{i:02d}" for i in range(1, 12)])
V_COLS = [f"V{i}" for i in range(1, 340)]
CAT_BASE = (["ProductCD", "card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2",
             "P_emaildomain", "R_emaildomain", "P_email_provider", "R_email_provider", "email_match"]
            + [f"M{i}" for i in range(1, 10)]
            + [f"id_{i}" for i in range(12, 39)]
            + ["DeviceType", "DeviceInfo", "os_name", "browser", "device_brand", "hour", "dow", "has_identity"])
FREQ_CANDIDATES = ["card1", "card2", "card5", "addr1", "P_emaildomain", "R_emaildomain", "DeviceInfo", "id_31", "id_33"]


# --------------------------------------------------------------------------------------------- loading
def read_table(path, usecols=None) -> pd.DataFrame:
    """Read a Kaggle CSV with a memory-efficient dtype map; normalizes `id-XX` (test) to `id_XX` (train)."""
    raw_cols = pd.read_csv(path, nrows=0).columns.tolist()
    norm = {c: c.replace("-", "_") for c in raw_cols}
    dtypes = {c: ("object" if norm[c] in STR_COLS else "int32" if norm[c] == "TransactionID"
                  else "int8" if norm[c] == "isFraud" else "float32") for c in raw_cols}
    if usecols is not None:
        usecols = [c for c in raw_cols if norm[c] in usecols]
    return pd.read_csv(path, dtype=dtypes, usecols=usecols).rename(columns=norm)


def load_raw(raw_dir, part: str = "train") -> pd.DataFrame:
    """Load `{part}_transaction.csv` + `{part}_identity.csv` and left-join them on TransactionID."""
    raw_dir = Path(raw_dir)
    ident = read_table(raw_dir / f"{part}_identity.csv")
    df = read_table(raw_dir / f"{part}_transaction.csv").merge(ident, on="TransactionID", how="left")
    df["has_identity"] = df["TransactionID"].isin(ident["TransactionID"]).astype("int8")
    return df


# --------------------------------------------------------------------------------- feature engineering
def add_uid(d: pd.DataFrame) -> pd.DataFrame:
    """Pseudo client id: card1 + billing address + card 'start day' (day - D1). Modifies `d` in place."""
    d["day"] = (d["TransactionDT"] // DAY).astype("int32")
    d["D1n"] = d["day"] - d["D1"]
    d["uid"] = d["card1"].astype(str) + "_" + d["addr1"].astype(str) + "_" + d["D1n"].astype(str)
    return d


def _first_token(s: pd.Series, pattern, lower=False, regex=False) -> pd.Series:
    """First token of a string column, NaN stays NaN. Works even when the column holds only missing values
    (e.g. a single demo row), where pandas would otherwise infer a float column and reject `.str`."""
    present = s.notna()
    out = pd.Series(np.nan, index=s.index, dtype=object)
    if present.any():
        tok = s[present].astype(str).str.split(pattern, regex=regex).str[0]
        out[present] = tok.str.lower() if lower else tok
    return out


def engineer(d: pd.DataFrame) -> pd.DataFrame:
    """Row-wise features that need no fitting (safe to apply to any split)."""
    d = add_uid(d.copy())
    d["hour"] = ((d["TransactionDT"] // 3600) % 24).astype("int8")
    d["dow"] = (d["day"] % 7).astype("int8")
    d["amt_cents"] = (d["TransactionAmt"] - np.floor(d["TransactionAmt"])).astype("float32")
    for p in ["P", "R"]:
        d[f"{p}_email_provider"] = _first_token(d[f"{p}_emaildomain"], ".")
    d["email_match"] = np.where(d["R_emaildomain"].isna(), np.nan,
                                (d["P_emaildomain"] == d["R_emaildomain"]).astype(float))
    d["os_name"] = _first_token(d["id_30"], " ")
    d["browser"] = _first_token(d["id_31"], " ", lower=True)
    d["device_brand"] = _first_token(d["DeviceInfo"], r"[ \-/_]", lower=True, regex=True)
    return d


def chronological_split(dt: np.ndarray, fracs=(0.70, 0.15, 0.15)) -> np.ndarray:
    """Return 'train'/'valid'/'holdout' labels by time order (no shuffling: the test period is in the future)."""
    order = np.argsort(dt, kind="stable")
    n = len(dt)
    cut1, cut2 = int(n * fracs[0]), int(n * (fracs[0] + fracs[1]))
    labels = np.empty(n, dtype=object)
    labels[order[:cut1]], labels[order[cut1:cut2]], labels[order[cut2:]] = "train", "valid", "holdout"
    return labels


# --------------------------------------------------------------------------------------- encoders
class CategoricalTokenizer:
    """Per-column vocabulary. Token 0 = missing, 1 = rare/unseen, 2..K = values seen >= min_count times."""
    MISSING, RARE = 0, 1

    def __init__(self, min_count: int = 20):
        self.min_count = min_count

    def fit(self, d, cols):
        self.cols, self.vocab = list(cols), {}
        for c in self.cols:
            vc = d[c].dropna().astype(str).value_counts()
            vc = vc[vc >= self.min_count]
            # deterministic ids: by count, ties broken alphabetically (value_counts tie order differs across
            # pandas versions, which would silently change token ids between machines)
            ordered = sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))
            self.vocab[c] = {v: i + 2 for i, (v, _) in enumerate(ordered)}
        self.cardinalities = [len(self.vocab[c]) + 2 for c in self.cols]
        return self

    def transform(self, d) -> np.ndarray:
        out = np.zeros((len(d), len(self.cols)), dtype=np.int32)
        for j, c in enumerate(self.cols):
            s = d[c]
            present = s.notna().values
            out[present, j] = s[present].astype(str).map(self.vocab[c]).fillna(self.RARE).astype(np.int32).values
        return out


class FrequencyEncoder:
    """Share of training rows with the same value (numeric view of high-cardinality columns)."""

    def fit(self, d, cols):
        self.cols = list(cols)
        self.freq = {c: d[c].dropna().astype(str).value_counts(normalize=True).to_dict() for c in self.cols}
        return self

    def transform(self, d) -> pd.DataFrame:
        return pd.DataFrame({f"{c}_freq": d[c].astype(str).map(self.freq[c]).where(d[c].notna()).astype("float32")
                             for c in self.cols}, index=d.index)


class NumericScaler:
    """Clip to train quantiles [0.1%, 99.9%] -> signed log1p if |skew| > 2 -> z-score. NaN -> 0 + mask."""

    def fit(self, X: np.ndarray, cols):
        self.cols = list(cols)
        X = X.astype(np.float64)
        self.lo, self.hi = np.nanquantile(X, 0.001, axis=0), np.nanquantile(X, 0.999, axis=0)
        Xc = np.clip(X, self.lo, self.hi)
        self.log = np.abs(pd.DataFrame(Xc).skew().fillna(0).values) > 2
        Xc[:, self.log] = np.sign(Xc[:, self.log]) * np.log1p(np.abs(Xc[:, self.log]))
        self.mean, self.std = np.nanmean(Xc, axis=0), np.nanstd(Xc, axis=0)
        self.std[self.std < 1e-6] = 1.0
        return self

    def transform(self, X: np.ndarray):
        X = np.clip(X.astype(np.float64), self.lo, self.hi)
        X[:, self.log] = np.sign(X[:, self.log]) * np.log1p(np.abs(X[:, self.log]))
        X = (X - self.mean) / self.std
        mask = np.isnan(X)
        return np.nan_to_num(X, nan=0.0).astype(np.float32), mask.astype(np.uint8)


# ----------------------------------------------------------------------------------- column pruning
def is_uninformative(s: pd.Series, max_missing=0.90, max_dominance=0.995) -> bool:
    if s.isna().mean() > max_missing:
        return True
    vc = s.value_counts(normalize=True, dropna=True)
    return len(vc) <= 1 or vc.iloc[0] > max_dominance


def reduce_v_block(train: pd.DataFrame, v_cols, thr=0.90, sample=150_000, seed=42):
    """Group V columns by identical missing count (same Vesta block); inside a block keep a column only if its
    |Pearson rho| with every already-kept column is < thr."""
    s = train[v_cols].sample(min(sample, len(train)), random_state=seed)
    nan_cnt = s.isna().sum()
    kept = []
    for _, cols in nan_cnt.groupby(nan_cnt):
        cols = list(cols.index)
        corr = s[cols].corr().abs()
        block = []
        for c in cols:
            if all(corr.loc[c, k] < thr for k in block):
                block.append(c)
        kept += block
    return kept


# ---------------------------------------------------------------------------------- the pipeline
class FraudPreprocessor:
    """Raw (merged) transactions -> (X_num, M_num, X_cat) arrays for the neural models."""

    def __init__(self, min_count=20, max_missing=0.90, v_corr=0.90, seed=42):
        self.min_count, self.max_missing, self.v_corr, self.seed = min_count, max_missing, v_corr, seed

    # label-free behavioural aggregates per pseudo-client (may use unlabeled data: no label involved)
    def fit_aggregates(self, ref: pd.DataFrame):
        g = ref.groupby("uid")["TransactionAmt"]
        self.uid_agg = pd.DataFrame({"uid_count": g.size(), "uid_amt_mean": g.mean(),
                                     "uid_amt_std": g.std()}).astype("float32")
        self.card1_counts = ref["card1"].value_counts()
        return self

    def add_aggregates(self, d: pd.DataFrame) -> pd.DataFrame:
        d = d.drop(columns=[c for c in self.uid_agg.columns if c in d.columns]).join(self.uid_agg, on="uid")
        d["amt_div_uid_mean"] = (d["TransactionAmt"] / d["uid_amt_mean"]).astype("float32")
        d["card1_count"] = d["card1"].map(self.card1_counts).astype("float32")
        return d

    def prepare(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Raw merged rows -> engineered rows with aggregates (what `fit`/`transform` expect)."""
        return self.add_aggregates(engineer(raw))

    def fit(self, train: pd.DataFrame):
        dropped = {c: "missing/constant" for c in NUM_BASE + V_COLS + CAT_BASE
                   if is_uninformative(train[c], self.max_missing)}
        v_candidates = [c for c in V_COLS if c not in dropped]
        v_keep = reduce_v_block(train, v_candidates, self.v_corr, seed=self.seed)
        dropped.update({c: "redundant V" for c in v_candidates if c not in v_keep})
        self.dropped = dropped
        self.num_cols = [c for c in NUM_BASE if c not in dropped] + v_keep
        self.cat_cols = [c for c in CAT_BASE if c not in dropped]
        self.freq_cols = [c for c in FREQ_CANDIDATES if c in self.cat_cols]
        self.tokenizer = CategoricalTokenizer(self.min_count).fit(train, self.cat_cols)
        self.freq = FrequencyEncoder().fit(train, self.freq_cols)
        self.num_features = self.num_cols + [f"{c}_freq" for c in self.freq_cols]
        self.scaler = NumericScaler().fit(self._numeric_frame(train).values, self.num_features)
        return self

    def _numeric_frame(self, d):
        return pd.concat([d[self.num_cols].astype("float32"), self.freq.transform(d)], axis=1)

    def transform(self, d: pd.DataFrame) -> dict:
        X_num, M_num = self.scaler.transform(self._numeric_frame(d).values)
        return {"X_num": X_num, "M_num": M_num, "X_cat": self.tokenizer.transform(d)}

    @property
    def cat_cardinalities(self):
        return self.tokenizer.cardinalities

    def meta(self) -> dict:
        return {"num_features": self.num_features, "cat_features": self.cat_cols,
                "cat_cardinalities": self.cat_cardinalities, "dropped_columns": self.dropped}

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "FraudPreprocessor":
        with open(path, "rb") as f:
            return pickle.load(f)


# ------------------------------------------------------------------------------- processed arrays
SPLITS = ("train", "valid", "holdout")


def load_split(processed_dir, name: str) -> dict:
    with np.load(Path(processed_dir) / f"{name}.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def load_meta(processed_dir) -> dict:
    import json
    return json.loads((Path(processed_dir) / "meta.json").read_text())
