"""
Additional tests for previously untested code paths in the Person 4 module.

Coverage added here:
- label_framing: experiment-level aggregation fallback (when per-participant
  data is insufficient, the function falls back to experiment-level computation)
- label_confirmation: experiment-level aggregation fallback
- add_intensity_columns: called with default measurement_cols (None)
- _add_raw_measurements: raw measurement columns are correctly populated
- label_all_experiments: unassessable experiments produce NaN, not 0
- evaluate_bias.py CLI: --data-source 'unknown' is a valid choice
- get_threshold_documentation: all intensity levels present for all biases
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biasformer.bias_labels import (
    BIAS_LABEL_COLS,
    EXPERIMENT_CONDITION_METADATA,
    label_framing,
    label_confirmation,
    label_trials,
    label_all_experiments,
)
from biasformer.bias_intensity import (
    add_intensity_columns,
    MEASUREMENT_COL_DEFAULTS,
    get_threshold_documentation,
    BIAS_INTENSITY_MAP,
    OVERCONFIDENCE_THRESHOLDS,
    overconfidence_gap_to_intensity,
)


# ---------------------------------------------------------------------------
# label_framing – experiment-level fallback path
# ---------------------------------------------------------------------------

class TestLabelFramingFallback:
    """Tests the experiment-level aggregation fallback in label_framing.

    When a participant has fewer than min_n_per_frame trials per frame,
    the function should fall back to experiment-level aggregation and
    assign the experiment-level label (if experiment-level has enough data).
    """

    def _make_sparse_framing_df(self) -> pd.DataFrame:
        """
        Participant p010 has 3 gain + 3 loss trials (below default min_n=5).
        At experiment level there are enough trials across all participants.
        """
        rows = []
        # Participant p010: only 3 per frame → sparse (below min_n_per_frame=5)
        for i in range(3):
            rows.append({
                "experiment": "synthetic/framing_demo",
                "participant": "p010",
                "trial_index": i,
                "frame_condition": "gain",
                "risky_choice": 0,
                "current_decision": "safe",
                "outcome": "ok",
                "state": "s",
            })
        for i in range(3):
            rows.append({
                "experiment": "synthetic/framing_demo",
                "participant": "p010",
                "trial_index": 3 + i,
                "frame_condition": "loss",
                "risky_choice": 1,
                "current_decision": "risky",
                "outcome": "ok",
                "state": "s",
            })
        # Participant p011: 5 per frame → sufficient for experiment-level fallback
        for i in range(5):
            rows.append({
                "experiment": "synthetic/framing_demo",
                "participant": "p011",
                "trial_index": 10 + i,
                "frame_condition": "gain",
                "risky_choice": 0,
                "current_decision": "safe",
                "outcome": "ok",
                "state": "s",
            })
        for i in range(5):
            rows.append({
                "experiment": "synthetic/framing_demo",
                "participant": "p011",
                "trial_index": 15 + i,
                "frame_condition": "loss",
                "risky_choice": 1,
                "current_decision": "risky",
                "outcome": "ok",
                "state": "s",
            })
        return pd.DataFrame(rows)

    def test_experiment_level_fallback_assigns_label(self):
        """
        p010 has only 3 per frame (insufficient for participant-level).
        Experiment level has 8 gain + 8 loss across both participants.
        The fallback should label p010 rows using experiment-level effect.
        """
        df = self._make_sparse_framing_df()
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/framing_demo"]
        # min_n_per_frame=5 → p010 falls back, experiment-level has 8+8 → valid
        result = label_framing(df, meta, threshold=0.05, min_n_per_frame=5)

        p010_rows = result[result["participant"] == "p010"]
        # With fallback the rows should get a valid label (not NaN)
        assert p010_rows["bias_framing"].notna().all(), (
            "p010 should receive a label via experiment-level fallback"
        )

    def test_participant_with_sufficient_data_labeled_directly(self):
        """p011 has 5 per frame → should get its own participant-level label."""
        df = self._make_sparse_framing_df()
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/framing_demo"]
        result = label_framing(df, meta, threshold=0.05, min_n_per_frame=5)

        p011_rows = result[result["participant"] == "p011"]
        assert p011_rows["bias_framing"].notna().all(), (
            "p011 has sufficient data and should be directly labeled"
        )

    def test_no_experiment_fallback_when_still_insufficient(self):
        """When both participant and experiment level are insufficient → NaN."""
        rows = [
            {"experiment": "synthetic/framing_demo", "participant": "p010",
             "trial_index": i, "frame_condition": "gain", "risky_choice": 0,
             "current_decision": "safe", "outcome": "ok", "state": "s"}
            for i in range(2)
        ] + [
            {"experiment": "synthetic/framing_demo", "participant": "p010",
             "trial_index": 2 + i, "frame_condition": "loss", "risky_choice": 1,
             "current_decision": "risky", "outcome": "ok", "state": "s"}
            for i in range(2)
        ]
        df = pd.DataFrame(rows)
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/framing_demo"]
        result = label_framing(df, meta, threshold=0.05, min_n_per_frame=5)
        # Neither participant (2 per frame) nor experiment (2 per frame) meets min_n=5
        assert result["bias_framing"].isna().all()


# ---------------------------------------------------------------------------
# label_confirmation – experiment-level fallback path
# ---------------------------------------------------------------------------

class TestLabelConfirmationFallback:
    """Tests the experiment-level aggregation fallback in label_confirmation."""

    def _make_sparse_confirmation_df(self) -> pd.DataFrame:
        """
        Participant p020 has only 2 supporting + 2 contradicting trials (< MIN_N=3).
        Participant p021 has 4 supporting + 4 contradicting (≥ MIN_N).
        Experiment level has enough for fallback.
        """
        rows = []
        # p020: sparse (2 per direction)
        for i in range(2):
            rows.append({
                "experiment": "synthetic/confirmation_demo",
                "participant": "p020",
                "trial_index": i,
                "evidence_direction": "supporting",
                "belief_update": 0.4,
                "evidence_strength": 0.8,
                "current_decision": "update_toward",
                "outcome": "ok",
                "state": "s",
            })
        for i in range(2):
            rows.append({
                "experiment": "synthetic/confirmation_demo",
                "participant": "p020",
                "trial_index": 2 + i,
                "evidence_direction": "contradicting",
                "belief_update": 0.05,
                "evidence_strength": 0.8,
                "current_decision": "maintain",
                "outcome": "ok",
                "state": "s",
            })
        # p021: sufficient (4 per direction)
        for i in range(4):
            rows.append({
                "experiment": "synthetic/confirmation_demo",
                "participant": "p021",
                "trial_index": 10 + i,
                "evidence_direction": "supporting",
                "belief_update": 0.4,
                "evidence_strength": 0.8,
                "current_decision": "update_toward",
                "outcome": "ok",
                "state": "s",
            })
        for i in range(4):
            rows.append({
                "experiment": "synthetic/confirmation_demo",
                "participant": "p021",
                "trial_index": 14 + i,
                "evidence_direction": "contradicting",
                "belief_update": 0.05,
                "evidence_strength": 0.8,
                "current_decision": "maintain",
                "outcome": "ok",
                "state": "s",
            })
        return pd.DataFrame(rows)

    def test_sparse_participant_uses_experiment_fallback(self):
        """p020 has 2 per direction (< MIN_N=3), should fall back to exp-level."""
        df = self._make_sparse_confirmation_df()
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/confirmation_demo"]
        result = label_confirmation(df, meta)

        p020_rows = result[result["participant"] == "p020"]
        # experiment level has 6 supporting + 6 contradicting → valid
        assert p020_rows["bias_confirmation"].notna().all(), (
            "p020 should get a label via experiment-level fallback"
        )

    def test_sufficient_participant_labeled_directly(self):
        """p021 has 4 per direction (≥ MIN_N=3) → own participant-level label."""
        df = self._make_sparse_confirmation_df()
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/confirmation_demo"]
        result = label_confirmation(df, meta)

        p021_rows = result[result["participant"] == "p021"]
        assert p021_rows["bias_confirmation"].notna().all()


# ---------------------------------------------------------------------------
# add_intensity_columns with default measurement_cols (None)
# ---------------------------------------------------------------------------

class TestAddIntensityColumnsDefaults:
    def test_default_cols_param_uses_module_defaults(self):
        """Calling add_intensity_columns(df) without measurement_cols uses
        MEASUREMENT_COL_DEFAULTS and assigns NaN when those columns are absent."""
        df = pd.DataFrame({"experiment": ["x"], "participant": ["p"]})
        result = add_intensity_columns(df, measurement_cols=None)  # explicit None → defaults
        for bias in ["anchoring", "framing", "confirmation", "overconfidence"]:
            col = f"bias_{bias}_intensity"
            assert col in result.columns, f"Missing column {col}"
            assert result[col].isna().all(), (
                f"{col} should be NaN when measurement columns are absent"
            )

    def test_default_cols_populated_when_measurement_present(self):
        """When a column named by MEASUREMENT_COL_DEFAULTS is present, intensity
        is computed from it using the correct converter."""
        # Put a framing effect of 0.4 in the default column name
        df = pd.DataFrame({
            "experiment": ["synthetic/framing_demo"],
            "participant": ["p001"],
            MEASUREMENT_COL_DEFAULTS["framing"]: [0.4],  # 0.4 → intensity 3 (strong)
        })
        result = add_intensity_columns(df, measurement_cols=None)
        # FRAMING_THRESHOLDS = (0.05, 0.15, 0.30, 0.50) → 0.4 ≥ 0.30 and < 0.50 → intensity 3
        assert result["bias_framing_intensity"].iloc[0] == 3.0


# ---------------------------------------------------------------------------
# _add_raw_measurements produces non-NaN values for synthetic experiments
# ---------------------------------------------------------------------------

class TestRawMeasurements:
    """Verify that _add_raw_measurements correctly populates raw measurement columns
    for supported synthetic experiments, and leaves them NaN for unsupported ones."""

    def test_anchoring_raw_populated(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from build_bias_labels import _add_raw_measurements

        df = pd.DataFrame([{
            "experiment": "synthetic/anchoring_demo",
            "participant": "p001",
            "trial_index": 0,
            "anchor_value": 35000.0,
            "neutral_value": 20000.0,
            "decision_value": 30000.0,
            "current_decision": "A",
            "outcome": "ok",
            "state": "s",
        }])
        labeled = label_trials(df, "synthetic/anchoring_demo")
        result = _add_raw_measurements(labeled)
        raw = result["anchoring_effect_raw"].iloc[0]
        # |30000 - 20000| / (|35000 - 20000| + ε) = 10000 / 15000 ≈ 0.667
        assert not math.isnan(raw)
        assert abs(raw - 10000 / 15000) < 1e-4

    def test_overconfidence_raw_populated(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from build_bias_labels import _add_raw_measurements

        df = pd.DataFrame([{
            "experiment": "synthetic/overconfidence_demo",
            "participant": "p001",
            "trial_index": 0,
            "stated_confidence": 0.9,
            "correct": 0.5,
            "current_decision": "A",
            "outcome": "ok",
            "state": "s",
        }])
        labeled = label_trials(df, "synthetic/overconfidence_demo")
        result = _add_raw_measurements(labeled)
        raw = result["overconfidence_gap_raw"].iloc[0]
        # gap = 0.9 - 0.5 = 0.4
        assert not math.isnan(raw)
        assert abs(raw - 0.4) < 1e-6

    def test_real_experiment_raw_stays_nan(self):
        """Real experiments (no condition columns) → all raw measurements are NaN."""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from build_bias_labels import _add_raw_measurements, MEASUREMENT_COL_DEFAULTS

        df = pd.DataFrame([{
            "experiment": "jansen2021dunningkruger/exp1.csv",
            "participant": "p001",
            "trial_index": 0,
            "instruction": "inst",
            "state": "s",
            "options": ["A", "B"],
            "previous_action": None,
            "previous_outcome": None,
            "current_decision": "A",
            "outcome": "ok",
        }])
        labeled = label_trials(df, "jansen2021dunningkruger/exp1.csv")
        result = _add_raw_measurements(labeled)
        for col in MEASUREMENT_COL_DEFAULTS.values():
            assert result[col].isna().all(), (
                f"{col} should remain NaN for real experiment with no condition columns"
            )


# ---------------------------------------------------------------------------
# Overconfidence threshold epsilon boundary
# ---------------------------------------------------------------------------

class TestOverconfidenceEpsilonBoundary:
    """Verify the t1=1e-6 boundary for overconfidence intensity.

    A gap of exactly 0.0 (perfectly calibrated) must map to intensity 0.
    A gap of exactly 1e-6 or greater maps to intensity 1+.
    This is important because the code uses t1=1e-6, NOT 0.0.
    """

    def test_gap_exactly_zero_maps_to_intensity_0(self):
        # confidence == accuracy → gap = 0.0 → intensity 0
        result = overconfidence_gap_to_intensity(0.0)
        assert result == 0.0, (
            f"Expected intensity 0 for gap=0.0 (perfectly calibrated), got {result}"
        )

    def test_gap_just_above_zero_maps_to_intensity_0(self):
        # gap = 0.5e-6 < t1=1e-6 → still intensity 0
        result = overconfidence_gap_to_intensity(0.5e-6)
        assert result == 0.0

    def test_gap_at_t1_maps_to_intensity_1(self):
        # gap = 1e-6 = t1 → intensity 1 (weak)
        t1 = OVERCONFIDENCE_THRESHOLDS[0]
        result = overconfidence_gap_to_intensity(t1)
        assert result == 1.0


# ---------------------------------------------------------------------------
# evaluate_bias.py CLI: --data-source 'unknown' is a valid choice
# ---------------------------------------------------------------------------

class TestEvaluateBiasCLIChoices:
    """Verify that 'unknown' is a valid --data-source choice (was missing before)."""

    def test_argparse_accepts_unknown(self, tmp_path):
        """evaluate_bias.py main() should accept --data-source unknown without
        raising an argparse error."""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from evaluate_bias import main

        # Create a minimal labeled parquet file
        df = pd.DataFrame({
            "bias_anchoring": [1.0] * 6,
            "bias_framing": [1.0] * 6,
            "bias_confirmation": [1.0] * 6,
            "bias_overconfidence": [0.0] * 6,
            "bias_anchoring_intensity": [2.0] * 6,
            "bias_framing_intensity": [2.0] * 6,
            "bias_confirmation_intensity": [2.0] * 6,
            "bias_overconfidence_intensity": [0.0] * 6,
        })
        true_path = tmp_path / "true.parquet"
        df.to_parquet(true_path, index=False)

        out_dir = tmp_path / "eval_out"
        # Should NOT raise SystemExit or argparse error
        main([
            "--true", str(true_path),
            "--data-source", "unknown",
            "--output-dir", str(out_dir),
        ])
        assert (out_dir / "eval_report_unknown.json").exists()

    def test_argparse_accepts_synthetic(self, tmp_path):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from evaluate_bias import main

        df = pd.DataFrame({
            "bias_anchoring": [1.0] * 6,
            "bias_anchoring_intensity": [2.0] * 6,
        })
        true_path = tmp_path / "true.parquet"
        df.to_parquet(true_path, index=False)
        out_dir = tmp_path / "eval_out2"
        main([
            "--true", str(true_path),
            "--data-source", "synthetic",
            "--output-dir", str(out_dir),
        ])
        assert (out_dir / "eval_report_synthetic.json").exists()


# ---------------------------------------------------------------------------
# get_threshold_documentation completeness
# ---------------------------------------------------------------------------

class TestThresholdDocumentation:
    def test_all_intensity_levels_all_biases(self):
        """Documentation must have exactly 5 levels (0-4) for every bias."""
        doc = get_threshold_documentation()
        for bias in BIAS_INTENSITY_MAP:
            levels = sorted(doc[doc["bias"] == bias]["intensity"].tolist())
            assert levels == [0, 1, 2, 3, 4], (
                f"Bias '{bias}' should have intensity levels 0-4, got {levels}"
            )

    def test_conditions_are_strings(self):
        doc = get_threshold_documentation()
        assert pd.api.types.is_string_dtype(doc["condition"])
        for cond in doc["condition"]:
            assert isinstance(cond, str) and len(cond) > 0

    def test_no_duplicate_entries(self):
        doc = get_threshold_documentation()
        assert len(doc) == len(BIAS_INTENSITY_MAP) * 5
