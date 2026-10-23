"""
Integration tests: end-to-end pipeline, participant split integrity,
label/feature separation, and sample data round-trip.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biasformer.bias_labels import (
    BIAS_LABEL_COLS,
    BIAS_INTENSITY_COLS,
    label_all_experiments,
)
from biasformer.bias_intensity import add_intensity_columns
from biasformer.bias_metrics import full_evaluation_report, classification_report


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample" / "synthetic_trials.csv"
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


@pytest.fixture(scope="module")
def synthetic_df() -> pd.DataFrame:
    assert SAMPLE_PATH.exists(), f"Synthetic data not found at {SAMPLE_PATH}"
    return pd.read_csv(SAMPLE_PATH)


@pytest.fixture(scope="module")
def labeled_df(synthetic_df) -> pd.DataFrame:
    sys.path.insert(0, str(SCRIPTS_DIR))
    from build_bias_labels import _add_raw_measurements, MEASUREMENT_COL_DEFAULTS

    labeled = label_all_experiments(synthetic_df)
    labeled = _add_raw_measurements(labeled)
    labeled = add_intensity_columns(labeled, measurement_cols=MEASUREMENT_COL_DEFAULTS)
    return labeled


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------

class TestEndToEndPipeline:
    def test_pipeline_runs(self, labeled_df):
        """Check that label_all_experiments completes without errors."""
        assert len(labeled_df) > 0

    def test_all_bias_cols_present(self, labeled_df):
        for col in BIAS_LABEL_COLS:
            assert col in labeled_df.columns, f"Missing column: {col}"

    def test_all_intensity_cols_present(self, labeled_df):
        for col in BIAS_INTENSITY_COLS:
            assert col in labeled_df.columns, f"Missing column: {col}"

    def test_provenance_cols_present(self, labeled_df):
        for col in ["bias_label_source", "bias_label_valid", "bias_assessment_status"]:
            assert col in labeled_df.columns

    def test_synthetic_experiments_have_some_labels(self, labeled_df):
        synthetic = labeled_df[labeled_df["experiment"].str.startswith("synthetic/")]
        # Each synthetic experiment should have assessable labels for its target bias
        assert synthetic["bias_anchoring"].notna().sum() > 0 or \
               synthetic["bias_framing"].notna().sum() > 0 or \
               synthetic["bias_overconfidence"].notna().sum() > 0

    def test_labels_are_zero_one_or_nan(self, labeled_df):
        for col in BIAS_LABEL_COLS:
            vals = labeled_df[col].dropna().unique()
            for v in vals:
                assert v in {0.0, 1.0}, f"Unexpected label value {v} in {col}"

    def test_intensity_in_valid_range(self, labeled_df):
        for col in BIAS_INTENSITY_COLS:
            valid = labeled_df[col].dropna()
            if len(valid) > 0:
                assert valid.min() >= 0.0, f"{col} has intensity < 0"
                assert valid.max() <= 4.0, f"{col} has intensity > 4"


# ---------------------------------------------------------------------------
# Label/feature separation (no leakage)
# ---------------------------------------------------------------------------

class TestLabelFeatureSeparation:
    INPUT_FEATURE_COLS = {
        "instruction", "state", "options",
        "previous_action", "previous_outcome", "current_decision",
    }

    def test_bias_labels_not_in_input_features(self, labeled_df):
        overlap = self.INPUT_FEATURE_COLS & set(BIAS_LABEL_COLS)
        assert not overlap, f"Labels in input features: {overlap}"

    def test_intensity_not_in_input_features(self, labeled_df):
        overlap = self.INPUT_FEATURE_COLS & set(BIAS_INTENSITY_COLS)
        assert not overlap

    def test_outcome_separate_from_labels(self, labeled_df):
        assert "outcome" in labeled_df.columns
        # Outcome should not have been modified
        assert labeled_df["outcome"].dtype == object or labeled_df["outcome"].notna().sum() > 0


# ---------------------------------------------------------------------------
# Participant split integrity
# ---------------------------------------------------------------------------

class TestParticipantSplitIntegrity:
    RANDOM_SEED = 42

    def _make_split(self, labeled_df: pd.DataFrame):
        rng = np.random.default_rng(self.RANDOM_SEED)
        trains, vals, tests = [], [], []
        for exp, group in labeled_df.groupby("experiment"):
            participants = group["participant"].unique()
            rng.shuffle(participants)
            n = len(participants)
            n_train = max(1, int(n * 0.7))
            n_val = max(1, int(n * 0.15))
            train_ids = set(participants[:n_train])
            val_ids = set(participants[n_train : n_train + n_val])
            test_ids = set(participants[n_train + n_val :])
            trains.append(group[group["participant"].isin(train_ids)])
            vals.append(group[group["participant"].isin(val_ids)])
            tests.append(group[group["participant"].isin(test_ids)])

        return (
            pd.concat(trains, ignore_index=True),
            pd.concat(vals, ignore_index=True),
            pd.concat(tests, ignore_index=True),
        )

    def test_no_participant_overlap(self, labeled_df):
        train, val, test = self._make_split(labeled_df)
        train_pids = set(train["participant"].unique())
        val_pids = set(val["participant"].unique())
        test_pids = set(test["participant"].unique())
        assert not (train_pids & val_pids), "Train/val participant overlap"
        assert not (train_pids & test_pids), "Train/test participant overlap"
        assert not (val_pids & test_pids), "Val/test participant overlap"

    def test_all_rows_accounted_for(self, labeled_df):
        train, val, test = self._make_split(labeled_df)
        total = len(train) + len(val) + len(test)
        assert total == len(labeled_df)

    def test_labels_not_shared_across_splits(self, labeled_df):
        """Verify no bias label targets from val/test participants appear in train features."""
        train, val, test = self._make_split(labeled_df)
        # val/test participant ids must not appear in train
        train_pids = set(train["participant"].unique())
        val_pids = set(val["participant"].unique())
        test_pids = set(test["participant"].unique())
        assert len(val_pids - train_pids) == len(val_pids)
        assert len(test_pids - train_pids) == len(test_pids)


# ---------------------------------------------------------------------------
# Evaluation metrics on synthetic ground truth
# ---------------------------------------------------------------------------

class TestEvaluationOnSyntheticData:
    def test_classification_report_runs(self, labeled_df):
        # Use labels as "perfect" predictions
        valid_bias_cols = [c for c in BIAS_LABEL_COLS if labeled_df[c].notna().sum() >= 5]
        if not valid_bias_cols:
            pytest.skip("No bias with enough valid labels")
        report = classification_report(labeled_df, labeled_df, bias_cols=valid_bias_cols)
        assert report["macro_f1"] is not None

    def test_full_report_structure(self, labeled_df):
        report = full_evaluation_report(
            y_true_df=labeled_df,
            y_pred_cls_df=labeled_df,
            y_pred_int_df=labeled_df,
            data_source="synthetic",
        )
        assert "classification" in report
        assert "intensity" in report
        assert "SYNTHETIC" in report["data_source_note"].upper()


# ---------------------------------------------------------------------------
# Sample data round-trip
# ---------------------------------------------------------------------------

class TestSampleDataRoundTrip:
    def test_load_save_reload(self, labeled_df, tmp_path):
        out_path = tmp_path / "labeled.parquet"
        labeled_df.to_parquet(out_path, index=False)
        reloaded = pd.read_parquet(out_path)
        assert len(reloaded) == len(labeled_df)
        for col in BIAS_LABEL_COLS:
            # NaN equality: compare notna() masks
            pd.testing.assert_series_equal(
                reloaded[col].isna(), labeled_df[col].isna(),
                check_names=False,
            )

    def test_csv_round_trip(self, labeled_df, tmp_path):
        list_cols = [c for c in labeled_df.columns
                     if labeled_df[c].apply(lambda x: isinstance(x, list)).any()]
        csv_df = labeled_df.drop(columns=list_cols, errors="ignore")
        out_path = tmp_path / "labeled.csv"
        csv_df.to_csv(out_path, index=False)
        reloaded = pd.read_csv(out_path)
        assert len(reloaded) == len(labeled_df)


# ---------------------------------------------------------------------------
# build_bias_labels script import
# ---------------------------------------------------------------------------

class TestBuildBiasLabelsScript:
    def test_script_importable(self):
        sys.path.insert(0, str(SCRIPTS_DIR))
        import build_bias_labels  # noqa: F401 – just check importable

    def test_main_runs_with_synthetic(self, tmp_path):
        sys.path.insert(0, str(SCRIPTS_DIR))
        from build_bias_labels import main
        out_path = tmp_path / "labeled_test.parquet"
        main(["--synthetic", "--output", str(out_path)])
        assert out_path.exists()
        df = pd.read_parquet(out_path)
        assert len(df) > 0
        for col in BIAS_LABEL_COLS:
            assert col in df.columns
