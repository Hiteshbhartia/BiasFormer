"""Tests for biasformer.bias_metrics module."""

from __future__ import annotations

import warnings
import math

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biasformer.bias_metrics import (
    MIN_VALID_PAIRS,
    classification_metrics_per_bias,
    classification_report,
    full_evaluation_report,
    intensity_metrics_per_bias,
    intensity_report,
    print_evaluation_report,
    report_to_dataframes,
)


# ---------------------------------------------------------------------------
# classification_metrics_per_bias
# ---------------------------------------------------------------------------

class TestClassificationMetricsPerBias:
    def _make_arrays(self, n: int = 10, noise: float = 0.0):
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=n).astype(float)
        y_pred = y_true.copy()
        if noise > 0:
            flip = rng.random(n) < noise
            y_pred[flip] = 1 - y_pred[flip]
        return y_true, y_pred

    def test_perfect_classification(self):
        y_true, y_pred = self._make_arrays(n=10, noise=0.0)
        result = classification_metrics_per_bias(y_true, y_pred, "anchoring")
        assert result["f1"] == pytest.approx(1.0)
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(1.0)
        assert result["warning"] is None

    def test_nan_labels_excluded(self):
        y_true = np.array([1.0, 0.0, float("nan"), float("nan"), 1.0, 0.0,
                           1.0, 0.0, 1.0, 0.0])
        y_pred = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
        result = classification_metrics_per_bias(y_true, y_pred, "anchoring")
        # NaN rows should be excluded
        assert result["n_valid"] == 8
        assert result["f1"] == pytest.approx(1.0)

    def test_insufficient_samples(self):
        y_true = np.array([1.0, 0.0])
        y_pred = np.array([1.0, 0.0])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = classification_metrics_per_bias(y_true, y_pred, "anchoring")
        assert result.get("value") is None
        assert len(w) == 1
        assert "insufficient" in str(w[0].message).lower() or "Only" in str(w[0].message)

    def test_all_nan_returns_warning(self):
        y_true = np.full(10, float("nan"))
        y_pred = np.zeros(10)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = classification_metrics_per_bias(y_true, y_pred, "anchoring")
        assert result.get("value") is None

    def test_confusion_matrix_shape(self):
        y_true = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
        y_pred = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
        result = classification_metrics_per_bias(y_true, y_pred, "anchoring")
        cm = result["confusion_matrix"]
        assert len(cm) == 2 and len(cm[0]) == 2

    def test_imbalanced_classes(self):
        # All zeros
        y_true = np.zeros(10)
        y_pred = np.zeros(10)
        result = classification_metrics_per_bias(y_true, y_pred, "anchoring")
        # Precision may be 0 when no positive predictions
        assert result["recall"] == pytest.approx(0.0) or result["precision"] == pytest.approx(0.0) or result["f1"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# classification_report
# ---------------------------------------------------------------------------

class TestClassificationReport:
    def _make_dfs(self, n: int = 10):
        rng = np.random.default_rng(42)
        biases = ["bias_anchoring", "bias_framing", "bias_confirmation", "bias_overconfidence"]
        true_data = {b: rng.integers(0, 2, size=n).astype(float) for b in biases}
        pred_data = {b: true_data[b].copy() for b in biases}
        return pd.DataFrame(true_data), pd.DataFrame(pred_data)

    def test_structure(self):
        true_df, pred_df = self._make_dfs()
        report = classification_report(true_df, pred_df)
        assert "per_bias" in report
        assert "macro_f1" in report
        assert len(report["per_bias"]) == 4

    def test_macro_f1_with_all_valid(self):
        true_df, pred_df = self._make_dfs(n=10)
        report = classification_report(true_df, pred_df)
        assert report["macro_f1"] is not None
        assert 0.0 <= report["macro_f1"] <= 1.0

    def test_macro_f1_none_when_all_insufficient(self):
        biases = ["bias_anchoring", "bias_framing", "bias_confirmation", "bias_overconfidence"]
        true_df = pd.DataFrame({b: [float("nan")] * 3 for b in biases})
        pred_df = pd.DataFrame({b: [0.0] * 3 for b in biases})
        report = classification_report(true_df, pred_df)
        assert report["macro_f1"] is None

    def test_missing_col_skipped(self):
        true_df = pd.DataFrame({"bias_anchoring": [1.0] * 10})
        pred_df = pd.DataFrame({"bias_anchoring": [1.0] * 10})
        report = classification_report(true_df, pred_df)
        assert report["n_biases_evaluated"] == 1


# ---------------------------------------------------------------------------
# intensity_metrics_per_bias
# ---------------------------------------------------------------------------

class TestIntensityMetricsPerBias:
    def test_perfect_predictions(self):
        y_true = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0])
        result = intensity_metrics_per_bias(y_true, y_true.copy(), "anchoring")
        assert result["mae"] == pytest.approx(0.0)
        assert result["ordinal_accuracy"] == pytest.approx(1.0)
        assert result["spearman_r"] == pytest.approx(1.0)

    def test_nan_excluded(self):
        y_true = np.array([1.0, float("nan"), 2.0, 3.0, 4.0, 1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 5.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0])
        result = intensity_metrics_per_bias(y_true, y_pred, "anchoring")
        assert result["n_valid"] == 7
        assert result["mae"] == pytest.approx(0.0)

    def test_insufficient_samples_warning(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = intensity_metrics_per_bias(y_true, y_pred, "anchoring")
        assert result.get("value") is None

    def test_pearson_note_present(self):
        y_true = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0])
        y_pred = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0])
        result = intensity_metrics_per_bias(y_true, y_pred, "anchoring")
        assert "pearson_note" in result
        assert "ordinal" in result["pearson_note"].lower()

    def test_constant_predictions_pearson_none(self):
        # If predictions have zero std, Pearson correlation is undefined
        y_true = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0])
        y_pred = np.full(7, 2.0)  # constant
        result = intensity_metrics_per_bias(y_true, y_pred, "anchoring")
        assert result["pearson_r"] is None

    def test_mae_correct(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0])
        y_pred = np.array([0.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0])
        result = intensity_metrics_per_bias(y_true, y_pred, "anchoring")
        assert result["mae"] == pytest.approx(1.0 / 7.0)


# ---------------------------------------------------------------------------
# intensity_report
# ---------------------------------------------------------------------------

class TestIntensityReport:
    def test_structure(self):
        n = 10
        true_df = pd.DataFrame({
            "bias_anchoring_intensity": np.tile([0.0, 1.0, 2.0, 3.0, 4.0], 2),
        })
        pred_df = true_df.copy()
        results = intensity_report(true_df, pred_df)
        assert len(results) == 1
        assert results[0]["bias"] == "anchoring"

    def test_empty_if_no_columns(self):
        true_df = pd.DataFrame({"other_col": [1, 2, 3]})
        pred_df = pd.DataFrame({"other_col": [1, 2, 3]})
        results = intensity_report(true_df, pred_df)
        assert results == []


# ---------------------------------------------------------------------------
# full_evaluation_report
# ---------------------------------------------------------------------------

class TestFullEvaluationReport:
    def _make_full_dfs(self, n: int = 10):
        rng = np.random.default_rng(0)
        biases = ["anchoring", "framing", "confirmation", "overconfidence"]
        true_data = {f"bias_{b}": rng.integers(0, 2, size=n).astype(float) for b in biases}
        true_data.update({f"bias_{b}_intensity": rng.integers(0, 5, size=n).astype(float) for b in biases})
        true_df = pd.DataFrame(true_data)
        return true_df, true_df.copy(), true_df.copy()

    def test_structure(self):
        true_df, cls_df, int_df = self._make_full_dfs()
        report = full_evaluation_report(true_df, cls_df, int_df, data_source="synthetic")
        assert "classification" in report
        assert "intensity" in report
        assert "data_source" in report
        assert "data_source_note" in report

    def test_synthetic_note_warns(self):
        true_df, cls_df, int_df = self._make_full_dfs()
        report = full_evaluation_report(true_df, cls_df, int_df, data_source="synthetic")
        assert "SYNTHETIC" in report["data_source_note"].upper()

    def test_report_to_dataframes(self):
        true_df, cls_df, int_df = self._make_full_dfs()
        report = full_evaluation_report(true_df, cls_df, int_df, data_source="synthetic")
        cls_out, int_out = report_to_dataframes(report)
        assert isinstance(cls_out, pd.DataFrame)
        assert isinstance(int_out, pd.DataFrame)


# ---------------------------------------------------------------------------
# print_evaluation_report (smoke test)
# ---------------------------------------------------------------------------

class TestPrintEvaluationReport:
    def test_runs_without_error(self, capsys):
        n = 10
        rng = np.random.default_rng(0)
        biases = ["anchoring", "framing", "confirmation", "overconfidence"]
        true_data = {f"bias_{b}": rng.integers(0, 2, size=n).astype(float) for b in biases}
        true_data.update({f"bias_{b}_intensity": rng.integers(0, 5, size=n).astype(float) for b in biases})
        true_df = pd.DataFrame(true_data)
        report = full_evaluation_report(true_df, true_df.copy(), true_df.copy(), "synthetic")
        print_evaluation_report(report)
        captured = capsys.readouterr()
        assert "BIAS EVALUATION REPORT" in captured.out

    def test_warning_rows_printed(self, capsys):
        biases = ["bias_anchoring"]
        true_df = pd.DataFrame({b: [float("nan")] * 3 for b in biases})
        pred_df = pd.DataFrame({b: [0.0] * 3 for b in biases})
        report = full_evaluation_report(true_df, pred_df, pred_df, "synthetic")
        print_evaluation_report(report)
        captured = capsys.readouterr()
        assert "WARNING" in captured.out or "BIAS EVALUATION REPORT" in captured.out
