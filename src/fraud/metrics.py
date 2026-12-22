"""Evaluation for imbalanced binary classification."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def best_f1_threshold(y, p) -> float:
    """Threshold that maximizes F1 (tuned on validation, then applied to holdout)."""
    if np.ptp(p) == 0:
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def recall_at_fpr(y, p, fpr_target=0.01) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(fpr_target, fpr, tpr))


def scores(y, p) -> dict:
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "recall@1%fpr": recall_at_fpr(y, p, 0.01)}


def full_report(y_valid, p_valid, y_hold, p_hold) -> dict:
    """Threshold-free scores on both splits + threshold-dependent metrics on holdout (threshold from valid)."""
    t = best_f1_threshold(y_valid, p_valid)
    pred = (p_hold >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_hold, pred, labels=[0, 1]).ravel()
    return {"valid": scores(y_valid, p_valid), "holdout": scores(y_hold, p_hold), "threshold": t,
            "holdout_at_threshold": {"precision": float(precision_score(y_hold, pred, zero_division=0)),
                                     "recall": float(recall_score(y_hold, pred)), "f1": float(f1_score(y_hold, pred)),
                                     "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}}
