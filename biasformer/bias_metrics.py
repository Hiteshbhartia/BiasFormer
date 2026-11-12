"""
biasformer.bias_metrics
=======================
Evaluation metrics for bias classification and intensity prediction.

All functions operate on numpy arrays (or pandas Series) and do NOT require
PyTorch.  They can be applied to model outputs after converting tensors to
numpy.

Classification metrics (per bias and overall):
    - Precision, Recall, F1 (binary, valid labels only)
    - Macro-F1 across biases
    - Support and valid-label counts
    - Confusion matrix

Intensity metrics (per bias):
    - Mean Absolute Error (MAE)
    - Ordinal accuracy (exact match)
    - Spearman rank correlation
    - Pearson correlation (flagged with assumption notes)
    - Valid-pair count

Important: metrics are only computed on valid (non-NaN) labels.
When sample sizes are insufficient (< MIN_VALID_PAIRS), a warning is returned.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)

from biasformer.bias_schema import BIAS_NAMES as _BIAS_NAMES
BIAS_NAMES = list(_BIAS_NAMES)
BIAS_LABEL_COLS = [f"bias_{b}" for b in BIAS_NAMES]
BIAS_INTENSITY_COLS = [f"bias_{b}_intensity" for b in BIAS_NAMES]

MIN_VALID_PAIRS = 5  # minimum valid pairs required to compute metrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _warn_insufficient(bias_name: str, n_valid: int, metric: str) -> dict[str, Any]:
    msg = (
        f"[{bias_name}] Only {n_valid} valid pair(s) for '{metric}' "
        f"(minimum required: {MIN_VALID_PAIRS}). Metric not computed."
    )
    warnings.warn(msg, UserWarning, stacklevel=3)
    logger.warning(msg)
    return {"value": None, "n_valid": n_valid, "warning": msg}


def _get_valid_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (true_valid, pred_valid, n_valid) after removing NaN ground truth."""
    mask = ~np.isnan(y_true.astype(float))
    return y_true[mask], y_pred[mask], int(mask.sum())


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------


def classification_metrics_per_bias(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bias_name: str,
) -> dict[str, Any]:
    """Compute precision, recall, F1, support for one bias.

    Parameters
    ----------
    y_true:
        1-D array of ground-truth labels (float 0.0, 1.0, or NaN).
    y_pred:
        1-D array of predicted labels (int or float 0/1).
    bias_name:
        Used in warning messages.

    Returns
    -------
    dict with keys: bias, precision, recall, f1, support, n_valid,
                    n_positive, confusion_matrix, warning (optional)
    """
    y_true_valid, y_pred_valid, n_valid = _get_valid_pairs(
        y_true.astype(float), y_pred.astype(float)
    )

    if n_valid < MIN_VALID_PAIRS:
        result = _warn_insufficient(bias_name, n_valid, "classification")
        result["bias"] = bias_name
        return result

    # Ensure integer labels for sklearn
    yt = y_true_valid.astype(int)
    yp = y_pred_valid.astype(int)

    precision = float(precision_score(yt, yp, zero_division=0))
    recall = float(recall_score(yt, yp, zero_division=0))
    f1 = float(f1_score(yt, yp, zero_division=0))
    n_positive = int(yt.sum())

    # Confusion matrix: handle case where only one class is present
    labels = [0, 1]
    cm = confusion_matrix(yt, yp, labels=labels)

    return {
        "bias": bias_name,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "support": n_valid,
        "n_valid": n_valid,
        "n_positive": n_positive,
        "n_negative": n_valid - n_positive,
        "confusion_matrix": cm.tolist(),
        "warning": None,
    }


def classification_report(
    y_true_df: pd.DataFrame,
    y_pred_df: pd.DataFrame,
    bias_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Compute classification metrics for all biases and macro-F1.

    Parameters
    ----------
    y_true_df:
        DataFrame with ground-truth bias label columns.
    y_pred_df:
        DataFrame with predicted bias label columns (same column names).
    bias_cols:
        Columns to evaluate. Defaults to all standard bias label columns.

    Returns
    -------
    dict:
        'per_bias' : list of per-bias metric dicts
        'macro_f1' : float or None
        'n_biases_evaluated' : int
    """
    if bias_cols is None:
        bias_cols = [c for c in BIAS_LABEL_COLS if c in y_true_df.columns]

    per_bias = []
    valid_f1s = []

    for col in bias_cols:
        bias_name = col.replace("bias_", "")
        if col not in y_true_df.columns or col not in y_pred_df.columns:
            logger.warning("Column '%s' missing from true or pred DataFrame.", col)
            continue

        result = classification_metrics_per_bias(
            y_true=y_true_df[col].to_numpy(),
            y_pred=y_pred_df[col].to_numpy(),
            bias_name=bias_name,
        )
        per_bias.append(result)
        if result.get("f1") is not None:
            valid_f1s.append(result["f1"])

    macro_f1 = float(np.mean(valid_f1s)) if valid_f1s else None

    return {
        "per_bias": per_bias,
        "macro_f1": round(macro_f1, 4) if macro_f1 is not None else None,
        "n_biases_evaluated": len(per_bias),
    }


# ---------------------------------------------------------------------------
# Intensity metrics
# ---------------------------------------------------------------------------


def intensity_metrics_per_bias(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bias_name: str,
    assume_ordinal: bool = True,
) -> dict[str, Any]:
    """Compute intensity prediction metrics for one bias.

    Parameters
    ----------
    y_true:
        1-D array of ground-truth intensity scores (float 0–4 or NaN).
    y_pred:
        1-D array of predicted intensity scores (float 0–4).
    bias_name:
        Used in warning messages.
    assume_ordinal:
        If True, compute ordinal accuracy and Spearman correlation.
        Pearson is always computed with a note about scale assumptions.

    Returns
    -------
    dict with keys: bias, mae, ordinal_accuracy, spearman_r, spearman_p,
                    pearson_r, pearson_p, n_valid, warning (optional)
    """
    y_true_valid, y_pred_valid, n_valid = _get_valid_pairs(
        y_true.astype(float), y_pred.astype(float)
    )

    if n_valid < MIN_VALID_PAIRS:
        result = _warn_insufficient(bias_name, n_valid, "intensity")
        result["bias"] = bias_name
        return result

    mae = float(np.mean(np.abs(y_true_valid - y_pred_valid)))  # kept at full precision

    # Ordinal accuracy: round predictions then check exact match
    ordinal_acc: float | None = None
    if assume_ordinal:
        pred_rounded = np.clip(np.round(y_pred_valid), 0, 4).astype(int)
        true_rounded = y_true_valid.astype(int)
        ordinal_acc = float(np.mean(pred_rounded == true_rounded))

    # Spearman correlation
    spearman_r: float | None = None
    spearman_p: float | None = None
    if assume_ordinal and n_valid >= MIN_VALID_PAIRS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sr = stats.spearmanr(y_true_valid, y_pred_valid)
        spearman_r = float(sr.statistic) if hasattr(sr, "statistic") else float(sr[0])
        spearman_p = float(sr.pvalue) if hasattr(sr, "pvalue") else float(sr[1])

    # Pearson correlation (note: assumes interval scale, which is an
    # approximation for ordinal data; interpret with caution)
    pearson_r: float | None = None
    pearson_p: float | None = None
    if np.std(y_true_valid) > 0 and np.std(y_pred_valid) > 0:
        pr = stats.pearsonr(y_true_valid, y_pred_valid)
        pearson_r = float(pr.statistic) if hasattr(pr, "statistic") else float(pr[0])
        pearson_p = float(pr.pvalue) if hasattr(pr, "pvalue") else float(pr[1])
    else:
        pearson_r = None
        pearson_p = None

    return {
        "bias": bias_name,
        "mae": mae,
        "ordinal_accuracy": round(ordinal_acc, 4) if ordinal_acc is not None else None,
        "spearman_r": round(spearman_r, 4) if spearman_r is not None else None,
        "spearman_p": round(spearman_p, 4) if spearman_p is not None else None,
        "pearson_r": round(pearson_r, 4) if pearson_r is not None else None,
        "pearson_p": round(pearson_p, 4) if pearson_p is not None else None,
        "n_valid": n_valid,
        "pearson_note": (
            "Pearson correlation assumes interval scale; treat with caution "
            "for ordinal data."
        ),
        "warning": None,
    }


def intensity_report(
    y_true_df: pd.DataFrame,
    y_pred_df: pd.DataFrame,
    intensity_cols: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Compute intensity metrics for all biases.

    Parameters
    ----------
    y_true_df:
        DataFrame with ground-truth intensity columns.
    y_pred_df:
        DataFrame with predicted intensity columns.
    intensity_cols:
        Columns to evaluate. Defaults to standard intensity columns.

    Returns
    -------
    List of per-bias metric dicts.
    """
    if intensity_cols is None:
        intensity_cols = [c for c in BIAS_INTENSITY_COLS if c in y_true_df.columns]

    results = []
    for col in intensity_cols:
        bias_name = col.replace("bias_", "").replace("_intensity", "")
        if col not in y_true_df.columns or col not in y_pred_df.columns:
            logger.warning("Column '%s' missing from true or pred DataFrame.", col)
            continue
        result = intensity_metrics_per_bias(
            y_true=y_true_df[col].to_numpy(),
            y_pred=y_pred_df[col].to_numpy(),
            bias_name=bias_name,
        )
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Full evaluation report
# ---------------------------------------------------------------------------


def full_evaluation_report(
    y_true_df: pd.DataFrame,
    y_pred_cls_df: pd.DataFrame,
    y_pred_int_df: pd.DataFrame,
    data_source: str = "unknown",
) -> dict[str, Any]:
    """Produce a complete evaluation report for bias classification + intensity.

    Parameters
    ----------
    y_true_df:
        DataFrame with both bias label and intensity ground-truth columns.
    y_pred_cls_df:
        DataFrame with predicted binary classification columns.
    y_pred_int_df:
        DataFrame with predicted intensity columns.
    data_source:
        'synthetic' or 'real' — used to annotate the report.

    Returns
    -------
    dict:
        'data_source'           : str
        'classification'        : dict from classification_report()
        'intensity'             : list from intensity_report()
        'data_source_note'      : str
    """
    if data_source == "synthetic":
        note = (
            "IMPORTANT: These metrics are computed on SYNTHETIC demonstration data. "
            "They do not represent performance on real human participants and "
            "cannot be cited as evidence of scientific validity."
        )
    else:
        note = (
            "Metrics computed on real experimental data. "
            "Validity depends on ground-truth label quality and sample size."
        )

    cls_report = classification_report(y_true_df, y_pred_cls_df)
    int_report = intensity_report(y_true_df, y_pred_int_df)

    return {
        "data_source": data_source,
        "classification": cls_report,
        "intensity": int_report,
        "data_source_note": note,
    }


def report_to_dataframes(
    report: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert a full evaluation report to two DataFrames (cls, intensity).

    Returns
    -------
    cls_df    : DataFrame of classification metrics
    int_df    : DataFrame of intensity metrics
    """
    cls_rows = []
    for row in report["classification"]["per_bias"]:
        flat = {k: v for k, v in row.items() if k != "confusion_matrix"}
        flat["macro_f1"] = report["classification"]["macro_f1"]
        flat["data_source"] = report["data_source"]
        cls_rows.append(flat)

    int_rows = []
    for row in report["intensity"]:
        flat = {k: v for k, v in row.items() if k != "pearson_note"}
        flat["data_source"] = report["data_source"]
        int_rows.append(flat)

    return pd.DataFrame(cls_rows), pd.DataFrame(int_rows)


def print_evaluation_report(report: dict[str, Any]) -> None:
    """Print a human-readable evaluation report to stdout."""
    print("\n" + "=" * 70)
    print(f"BIAS EVALUATION REPORT  |  Data source: {report['data_source']}")
    print("=" * 70)
    print(f"NOTE: {report['data_source_note']}\n")

    print("-- CLASSIFICATION " + "-" * 52)
    cls = report["classification"]
    print(f"  Macro-F1: {cls['macro_f1']}")
    for pb in cls["per_bias"]:
        if pb.get("warning"):
            print(f"  [{pb['bias']}] WARNING: {pb['warning']}")
        else:
            print(
                f"  [{pb['bias']}] "
                f"P={pb['precision']:.3f}  R={pb['recall']:.3f}  "
                f"F1={pb['f1']:.3f}  n={pb['n_valid']}  "
                f"(pos={pb['n_positive']}, neg={pb['n_negative']})"
            )

    print("\n-- INTENSITY " + "-" * 57)
    for pi in report["intensity"]:
        if pi.get("warning"):
            print(f"  [{pi['bias']}] WARNING: {pi['warning']}")
        else:
            print(
                f"  [{pi['bias']}] "
                f"MAE={pi['mae']:.3f}  OrdAcc={pi['ordinal_accuracy']}  "
                f"Spearman_r={pi['spearman_r']}  n={pi['n_valid']}"
            )
    print("=" * 70 + "\n")



# ---------------------------------------------------------------------------
# Imbalance-aware / ordinal-aware extensions (real-data evaluation)
# ---------------------------------------------------------------------------


def binary_extended_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Threshold-free and imbalance-robust binary metrics on valid labels.

    Returns accuracy, balanced accuracy, AUROC, Brier score and the
    positive rate.  AUROC is None when only one class is present.
    NaN ground truth is excluded; returns ``{"n_valid": n, "warning": ...}``
    when fewer than ``MIN_VALID_PAIRS`` valid labels exist.
    """
    from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

    yt, yp, n_valid = _get_valid_pairs(np.asarray(y_true, dtype=float), np.asarray(y_prob, dtype=float))
    if n_valid < MIN_VALID_PAIRS:
        return {"n_valid": n_valid, "warning": f"only {n_valid} valid labels"}
    yt = yt.astype(int)
    pred = (yp >= threshold).astype(int)
    both = len(np.unique(yt)) == 2
    return {
        "n_valid": n_valid,
        "positive_rate": float(yt.mean()),
        "accuracy": float((pred == yt).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(yt, pred)) if both else None,
        "auroc": float(roc_auc_score(yt, yp)) if both else None,
        "brier": float(brier_score_loss(yt, np.clip(yp, 0, 1))),
        "warning": None,
    }


def ordinal_extended_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 5) -> dict[str, Any]:
    """Quadratic-weighted Cohen's kappa, exact and within-one accuracy and
    MAE for integer ordinal predictions (valid labels only)."""
    from sklearn.metrics import cohen_kappa_score

    yt, yp, n_valid = _get_valid_pairs(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float))
    if n_valid < MIN_VALID_PAIRS:
        return {"n_valid": n_valid, "warning": f"only {n_valid} valid labels"}
    yt = yt.astype(int)
    yp = np.clip(np.round(yp), 0, n_classes - 1).astype(int)
    labels = list(range(n_classes))
    qwk = cohen_kappa_score(yt, yp, labels=labels, weights="quadratic") if len(set(yt) | set(yp)) > 1 else None
    return {
        "n_valid": n_valid,
        "mae": float(np.abs(yt - yp).mean()),
        "exact_accuracy": float((yt == yp).mean()),
        "within_one_accuracy": float((np.abs(yt - yp) <= 1).mean()),
        "quadratic_weighted_kappa": None if qwk is None or not np.isfinite(qwk) else float(qwk),
        "confusion_matrix": confusion_matrix(yt, yp, labels=labels).tolist(),
        "warning": None,
    }
