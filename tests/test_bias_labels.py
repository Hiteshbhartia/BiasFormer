"""Tests for biasformer.bias_labels module."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biasformer.bias_labels import (
    BIAS_LABEL_COLS,
    EXPERIMENT_CONDITION_METADATA,
    _compute_anchoring_effect,
    _nan_label,
    _safe_float,
    compute_confirmation_asymmetry,
    compute_framing_effect_group,
    compute_overconfidence_gap,
    get_labeling_report,
    label_all_experiments,
    label_anchoring,
    label_anchoring_single_trial,
    label_confirmation,
    label_framing,
    label_overconfidence,
    label_overconfidence_single_trial,
    label_trials,
)


# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------

def make_anchoring_df(n: int = 5, with_anchor: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        row = {
            "experiment": "synthetic/anchoring_demo",
            "participant": "p001",
            "trial_index": i,
            "state": "state",
            "current_decision": "high",
            "outcome": "ok",
        }
        if with_anchor:
            row["anchor_value"] = 30000.0
            row["neutral_value"] = 20000.0
            row["decision_value"] = rng.uniform(22000, 32000)
        rows.append(row)
    return pd.DataFrame(rows)


def make_framing_df() -> pd.DataFrame:
    """5 gain trials (mostly safe) + 5 loss trials (mostly risky)."""
    rows = []
    for i in range(5):
        rows.append({"experiment": "synthetic/framing_demo", "participant": "p010",
                     "trial_index": i, "frame_condition": "gain", "risky_choice": 0,
                     "current_decision": "safe", "outcome": "ok", "state": "s"})
    for i in range(5):
        rows.append({"experiment": "synthetic/framing_demo", "participant": "p010",
                     "trial_index": 5 + i, "frame_condition": "loss", "risky_choice": 1,
                     "current_decision": "risky", "outcome": "ok", "state": "s"})
    return pd.DataFrame(rows)


def make_confirmation_df() -> pd.DataFrame:
    rows = []
    for i in range(4):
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
    for i in range(4):
        rows.append({
            "experiment": "synthetic/confirmation_demo",
            "participant": "p020",
            "trial_index": 4 + i,
            "evidence_direction": "contradicting",
            "belief_update": 0.05,
            "evidence_strength": 0.8,
            "current_decision": "maintain",
            "outcome": "ok",
            "state": "s",
        })
    return pd.DataFrame(rows)


def make_overconfidence_df() -> pd.DataFrame:
    rows = []
    for i in range(5):
        rows.append({
            "experiment": "synthetic/overconfidence_demo",
            "participant": "p030",
            "trial_index": i,
            "stated_confidence": 0.9,
            "correct": 1.0,
            "current_decision": "A",
            "outcome": "correct",
            "state": "s",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# _compute_anchoring_effect
# ---------------------------------------------------------------------------

class TestComputeAnchoringEffect:
    def test_basic(self):
        effect = _compute_anchoring_effect(decision=28000, anchor=35000, neutral=20000)
        # |28000 - 20000| / (|35000 - 20000| + ε) ≈ 8000/15000 ≈ 0.533
        assert effect is not None
        assert abs(effect - 8000 / 15000) < 1e-6

    def test_none_when_inputs_none(self):
        assert _compute_anchoring_effect(None, 35000, 20000) is None
        assert _compute_anchoring_effect(28000, None, 20000) is None
        assert _compute_anchoring_effect(28000, 35000, None) is None

    def test_zero_denominator_returns_none(self):
        # anchor == neutral → denom ≈ ε, result is None
        result = _compute_anchoring_effect(decision=20000, anchor=20000, neutral=20000)
        assert result is None

    def test_non_numeric_inputs(self):
        assert _compute_anchoring_effect("high", 35000, 20000) is None

    def test_no_anchoring_effect(self):
        # Decision equals neutral: effect = 0
        effect = _compute_anchoring_effect(decision=20000, anchor=35000, neutral=20000)
        assert effect is not None
        assert abs(effect) < 1e-6


# ---------------------------------------------------------------------------
# _safe_float
# ---------------------------------------------------------------------------

class TestSafeFloat:
    def test_valid(self):
        assert _safe_float(3.14) == 3.14
        assert _safe_float("2.5") == 2.5
        assert _safe_float(0) == 0.0

    def test_invalid(self):
        assert _safe_float(None) is None
        assert _safe_float("abc") is None
        assert _safe_float(float("inf")) is None
        assert _safe_float(float("nan")) is None


# ---------------------------------------------------------------------------
# label_anchoring
# ---------------------------------------------------------------------------

class TestLabelAnchoring:
    def test_with_anchor_condition(self):
        df = make_anchoring_df(with_anchor=True)
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/anchoring_demo"]
        result = label_anchoring(df, meta)
        # All rows have anchor columns; labels should be 0 or 1 (not NaN)
        assert "bias_anchoring" in result.columns
        # At least some rows should be labeled
        assert result["bias_anchoring"].notna().sum() > 0

    def test_without_anchor_condition(self):
        df = make_anchoring_df(with_anchor=False)
        meta = {"has_anchor_condition": False}
        result = label_anchoring(df, meta)
        assert result["bias_anchoring"].isna().all()

    def test_missing_column(self):
        df = pd.DataFrame([{
            "experiment": "synthetic/anchoring_demo",
            "participant": "p001",
            "trial_index": 0,
            "anchor_value": 35000,
            # neutral_value intentionally missing
            "decision_value": 28000,
        }])
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/anchoring_demo"]
        result = label_anchoring(df, meta)
        assert result["bias_anchoring"].isna().all()


# ---------------------------------------------------------------------------
# label_anchoring_single_trial
# ---------------------------------------------------------------------------

class TestLabelAnchoringSingleTrial:
    def test_high_effect(self):
        row = pd.Series({
            "anchor_value": 35000,
            "neutral_value": 20000,
            "decision_value": 30000,  # pulled toward anchor; effect ≈ 0.667
        })
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/anchoring_demo"]
        label, reason = label_anchoring_single_trial(row, meta, threshold=0.10)
        assert label == 1.0
        assert "anchoring_effect" in reason

    def test_no_effect(self):
        row = pd.Series({
            "anchor_value": 35000,
            "neutral_value": 20000,
            "decision_value": 20000,  # exactly at neutral
        })
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/anchoring_demo"]
        label, reason = label_anchoring_single_trial(row, meta, threshold=0.10)
        assert label == 0.0

    def test_unassessable_experiment(self):
        row = pd.Series({"anchor_value": 35000, "neutral_value": 20000, "decision_value": 28000})
        meta = {"has_anchor_condition": False}
        label, reason = label_anchoring_single_trial(row, meta)
        assert math.isnan(label)
        assert "no_anchor_condition" in reason


# ---------------------------------------------------------------------------
# compute_framing_effect_group
# ---------------------------------------------------------------------------

class TestFramingEffectGroup:
    def test_strong_framing_effect(self):
        choices = pd.Series([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        frames = pd.Series(["gain"] * 5 + ["loss"] * 5)
        result = compute_framing_effect_group(choices, frames)
        assert result["valid"]
        assert result["effect"] == 1.0
        assert result["p_gain"] == 0.0
        assert result["p_loss"] == 1.0

    def test_insufficient_trials(self):
        choices = pd.Series([0, 0])
        frames = pd.Series(["gain", "loss"])
        result = compute_framing_effect_group(choices, frames, min_n_per_frame=5)
        assert not result["valid"]
        assert "insufficient" in result["reason"]

    def test_no_effect(self):
        choices = pd.Series([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        frames = pd.Series(["gain"] * 5 + ["loss"] * 5)
        result = compute_framing_effect_group(choices, frames)
        assert result["valid"]
        assert result["effect"] == 0.0

    def test_non_binary_choices(self):
        choices = pd.Series([0.5, 1.5, 0.5, 1.5, 0.5])
        frames = pd.Series(["gain"] * 3 + ["loss"] * 2)
        result = compute_framing_effect_group(choices, frames, min_n_per_frame=2)
        assert not result["valid"]


# ---------------------------------------------------------------------------
# label_framing
# ---------------------------------------------------------------------------

class TestLabelFraming:
    def test_with_frame_condition(self):
        df = make_framing_df()
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/framing_demo"]
        result = label_framing(df, meta, threshold=0.10, min_n_per_frame=3)
        assert "bias_framing" in result.columns
        # The participant chose safe under gain and risky under loss → strong effect
        labeled_mask = result["bias_framing"].notna()
        assert labeled_mask.sum() > 0

    def test_without_frame_condition(self):
        df = make_framing_df()
        meta = {"has_frame_condition": False}
        result = label_framing(df, meta)
        assert result["bias_framing"].isna().all()

    def test_missing_frame_col(self):
        df = make_framing_df().drop(columns=["frame_condition"])
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/framing_demo"]
        result = label_framing(df, meta)
        assert result["bias_framing"].isna().all()


# ---------------------------------------------------------------------------
# compute_confirmation_asymmetry
# ---------------------------------------------------------------------------

class TestConfirmationAsymmetry:
    def test_strong_asymmetry(self):
        updates = pd.Series([0.4, 0.4, 0.4, 0.4, 0.05, 0.05, 0.05, 0.05])
        directions = pd.Series(["supporting"] * 4 + ["contradicting"] * 4)
        result = compute_confirmation_asymmetry(updates, directions)
        assert result["valid"]
        assert result["asymmetry"] == pytest.approx(0.35)

    def test_insufficient_trials(self):
        updates = pd.Series([0.4, 0.05])
        directions = pd.Series(["supporting", "contradicting"])
        result = compute_confirmation_asymmetry(updates, directions)
        assert not result["valid"]

    def test_with_strength_normalization(self):
        updates = pd.Series([0.8, 0.8, 0.8, 0.8, 0.1, 0.1, 0.1, 0.1])
        directions = pd.Series(["supporting"] * 4 + ["contradicting"] * 4)
        strengths = pd.Series([1.0] * 8)
        result = compute_confirmation_asymmetry(updates, directions, evidence_strengths=strengths)
        assert result["valid"]
        # Normalized: same values → asymmetry should be about 0.7
        assert result["asymmetry"] == pytest.approx(0.7)

    def test_zero_evidence_strength_handled(self):
        updates = pd.Series([0.4, 0.4, 0.4, 0.05, 0.05, 0.05])
        directions = pd.Series(["supporting"] * 3 + ["contradicting"] * 3)
        strengths = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # one zero
        # Should not raise; zero strength row becomes NaN after division
        result = compute_confirmation_asymmetry(updates, directions, strengths)
        # Valid iff enough non-NaN values remain per group
        assert isinstance(result["valid"], bool)


# ---------------------------------------------------------------------------
# compute_overconfidence_gap
# ---------------------------------------------------------------------------

class TestOverconfidenceGap:
    def test_overconfident(self):
        gap = compute_overconfidence_gap(confidence=0.9, accuracy=0.5)
        assert gap == pytest.approx(0.4)

    def test_calibrated(self):
        gap = compute_overconfidence_gap(confidence=0.7, accuracy=0.7)
        assert gap == pytest.approx(0.0)

    def test_underconfident(self):
        gap = compute_overconfidence_gap(confidence=0.3, accuracy=0.7)
        assert gap == pytest.approx(-0.4)

    def test_with_scale_conversion(self):
        # confidence on 0–100 scale, accuracy on 0–1
        gap = compute_overconfidence_gap(
            confidence=90, accuracy=0.5,
            conf_scale=(0, 100), acc_scale=(0, 1),
        )
        assert gap == pytest.approx(0.4)

    def test_invalid_scale(self):
        gap = compute_overconfidence_gap(
            confidence=0.9, accuracy=0.5,
            conf_scale=(1.0, 1.0),  # zero range
        )
        assert gap is None

    def test_none_inputs(self):
        assert compute_overconfidence_gap(None, 0.5) is None
        assert compute_overconfidence_gap(0.9, None) is None

    def test_non_numeric(self):
        assert compute_overconfidence_gap("high", 0.5) is None


# ---------------------------------------------------------------------------
# label_overconfidence_single_trial
# ---------------------------------------------------------------------------

class TestLabelOverconfidenceSingleTrial:
    def test_overconfident_trial(self):
        row = pd.Series({"stated_confidence": 0.9, "correct": 0.0})
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/overconfidence_demo"]
        label, reason = label_overconfidence_single_trial(row, meta, threshold=0.0)
        assert label == 1.0

    def test_calibrated_trial(self):
        row = pd.Series({"stated_confidence": 0.5, "correct": 0.5})
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/overconfidence_demo"]
        label, reason = label_overconfidence_single_trial(row, meta, threshold=0.0)
        assert label == 0.0

    def test_no_confidence_data(self):
        row = pd.Series({"stated_confidence": 0.9, "correct": 1.0})
        meta = {"has_confidence_col": False}
        label, reason = label_overconfidence_single_trial(row, meta)
        assert math.isnan(label)

    def test_missing_confidence_column(self):
        row = pd.Series({"correct": 1.0})
        meta = EXPERIMENT_CONDITION_METADATA["synthetic/overconfidence_demo"]
        label, reason = label_overconfidence_single_trial(row, meta)
        assert math.isnan(label)


# ---------------------------------------------------------------------------
# label_trials (master function)
# ---------------------------------------------------------------------------

class TestLabelTrials:
    def test_real_experiment_all_unassessable(self):
        """Person 1's real experiments must produce all NaN labels."""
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
        result = label_trials(df, "jansen2021dunningkruger/exp1.csv")
        for col in BIAS_LABEL_COLS:
            assert result[col].isna().all(), f"{col} should be NaN for real experiment"
        assert (result["bias_label_source"] == "unassessable").all()
        assert (result["bias_label_valid"] == False).all()

    def test_synthetic_anchoring_has_labels(self):
        df = make_anchoring_df(n=3, with_anchor=True)
        result = label_trials(df, "synthetic/anchoring_demo")
        assert result["bias_anchoring"].notna().sum() > 0

    def test_provenance_columns_present(self):
        df = make_anchoring_df(n=3, with_anchor=True)
        result = label_trials(df, "synthetic/anchoring_demo")
        for col in ["bias_label_source", "bias_label_valid", "bias_assessment_status", "bias_label_reason"]:
            assert col in result.columns

    def test_unknown_experiment_all_unassessable(self):
        df = pd.DataFrame([{
            "experiment": "unknown/exp.csv",
            "participant": "p001",
            "trial_index": 0,
            "current_decision": "A",
            "outcome": "ok",
            "state": "s",
        }])
        result = label_trials(df, "unknown/exp.csv")
        for col in BIAS_LABEL_COLS:
            assert result[col].isna().all()


# ---------------------------------------------------------------------------
# label_all_experiments
# ---------------------------------------------------------------------------

class TestLabelAllExperiments:
    def test_preserves_row_count(self):
        df = pd.concat([
            make_anchoring_df(3, with_anchor=True),
            make_framing_df(),
            make_confirmation_df(),
            make_overconfidence_df(),
        ], ignore_index=True)
        result = label_all_experiments(df)
        assert len(result) == len(df)

    def test_bias_label_cols_present(self):
        df = make_overconfidence_df()
        result = label_all_experiments(df)
        for col in BIAS_LABEL_COLS:
            assert col in result.columns


# ---------------------------------------------------------------------------
# get_labeling_report
# ---------------------------------------------------------------------------

class TestGetLabelingReport:
    def test_report_shape(self):
        df = make_overconfidence_df()
        labeled = label_all_experiments(df)
        report = get_labeling_report(labeled)
        assert set(report.columns) >= {"experiment", "bias", "n_total", "n_labeled",
                                       "n_positive", "n_negative", "n_unassessable"}

    def test_report_percentages_sum(self):
        df = make_overconfidence_df()
        labeled = label_all_experiments(df)
        report = get_labeling_report(labeled)
        for _, row in report.iterrows():
            assert row["n_labeled"] + row["n_unassessable"] == row["n_total"]


# ---------------------------------------------------------------------------
# Numerical stability edge cases
# ---------------------------------------------------------------------------

class TestNumericalStability:
    def test_epsilon_in_denominator(self):
        # anchor == neutral: should not divide by zero
        result = _compute_anchoring_effect(20001, 20000, 20000)
        # denom = 0 + ε; result should be None (denom < epsilon * 10)
        assert result is None

    def test_inf_confidence_returns_none(self):
        gap = compute_overconfidence_gap(float("inf"), 0.5)
        assert gap is None

    def test_nan_confidence_returns_none(self):
        gap = compute_overconfidence_gap(float("nan"), 0.5)
        assert gap is None
