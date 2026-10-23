"""Tests for biasformer.bias_intensity module."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biasformer.bias_intensity import (
    ANCHORING_THRESHOLDS,
    BIAS_INTENSITY_MAP,
    CONFIRMATION_THRESHOLDS,
    FRAMING_THRESHOLDS,
    OVERCONFIDENCE_THRESHOLDS,
    add_intensity_columns,
    add_intensity_from_dict,
    anchoring_effect_to_intensity,
    confirmation_asymmetry_to_intensity,
    continuous_to_ordinal,
    framing_effect_to_intensity,
    get_threshold_documentation,
    overconfidence_gap_to_intensity,
)


# ---------------------------------------------------------------------------
# continuous_to_ordinal
# ---------------------------------------------------------------------------

class TestContinuousToOrdinal:
    THRESHOLDS = (0.05, 0.20, 0.40, 0.60)

    def test_level_0(self):
        assert continuous_to_ordinal(0.0, self.THRESHOLDS) == 0.0
        assert continuous_to_ordinal(0.049, self.THRESHOLDS) == 0.0

    def test_level_1(self):
        assert continuous_to_ordinal(0.05, self.THRESHOLDS) == 1.0
        assert continuous_to_ordinal(0.15, self.THRESHOLDS) == 1.0
        assert continuous_to_ordinal(0.199, self.THRESHOLDS) == 1.0

    def test_level_2(self):
        assert continuous_to_ordinal(0.20, self.THRESHOLDS) == 2.0
        assert continuous_to_ordinal(0.30, self.THRESHOLDS) == 2.0

    def test_level_3(self):
        assert continuous_to_ordinal(0.40, self.THRESHOLDS) == 3.0
        assert continuous_to_ordinal(0.55, self.THRESHOLDS) == 3.0

    def test_level_4(self):
        assert continuous_to_ordinal(0.60, self.THRESHOLDS) == 4.0
        assert continuous_to_ordinal(1.0, self.THRESHOLDS) == 4.0
        assert continuous_to_ordinal(100.0, self.THRESHOLDS) == 4.0

    def test_nan_returns_nan(self):
        result = continuous_to_ordinal(float("nan"), self.THRESHOLDS)
        assert math.isnan(result)

    def test_none_returns_nan(self):
        result = continuous_to_ordinal(None, self.THRESHOLDS)
        assert math.isnan(result)

    def test_invalid_thresholds_raises(self):
        with pytest.raises(ValueError):
            continuous_to_ordinal(0.5, (0.6, 0.5, 0.4, 0.3))  # decreasing

    def test_boundary_values(self):
        # Exactly at each boundary
        t1, t2, t3, t4 = self.THRESHOLDS
        assert continuous_to_ordinal(t1, self.THRESHOLDS) == 1.0
        assert continuous_to_ordinal(t2, self.THRESHOLDS) == 2.0
        assert continuous_to_ordinal(t3, self.THRESHOLDS) == 3.0
        assert continuous_to_ordinal(t4, self.THRESHOLDS) == 4.0


# ---------------------------------------------------------------------------
# anchoring_effect_to_intensity
# ---------------------------------------------------------------------------

class TestAnchoringEffectToIntensity:
    def test_levels(self):
        t1, t2, t3, t4 = ANCHORING_THRESHOLDS
        assert anchoring_effect_to_intensity(0.0) == 0.0
        assert anchoring_effect_to_intensity(t1) == 1.0
        assert anchoring_effect_to_intensity(t2) == 2.0
        assert anchoring_effect_to_intensity(t3) == 3.0
        assert anchoring_effect_to_intensity(t4) == 4.0

    def test_nan(self):
        assert math.isnan(anchoring_effect_to_intensity(None))

    def test_absolute_value(self):
        # Magnitude is taken, so negative inputs work the same as positive
        # (though anchoring effects should be non-negative in practice)
        val = 0.3
        assert anchoring_effect_to_intensity(-val) == anchoring_effect_to_intensity(val)


# ---------------------------------------------------------------------------
# framing_effect_to_intensity
# ---------------------------------------------------------------------------

class TestFramingEffectToIntensity:
    def test_levels(self):
        t1, t2, t3, t4 = FRAMING_THRESHOLDS
        assert framing_effect_to_intensity(0.0) == 0.0
        assert framing_effect_to_intensity(t1) == 1.0
        assert framing_effect_to_intensity(t2) == 2.0
        assert framing_effect_to_intensity(t3) == 3.0
        assert framing_effect_to_intensity(t4) == 4.0

    def test_full_effect(self):
        assert framing_effect_to_intensity(1.0) == 4.0

    def test_nan(self):
        assert math.isnan(framing_effect_to_intensity(None))


# ---------------------------------------------------------------------------
# confirmation_asymmetry_to_intensity
# ---------------------------------------------------------------------------

class TestConfirmationAsymmetryToIntensity:
    def test_levels(self):
        t1, t2, t3, t4 = CONFIRMATION_THRESHOLDS
        assert confirmation_asymmetry_to_intensity(0.0) == 0.0
        assert confirmation_asymmetry_to_intensity(t1) == 1.0
        assert confirmation_asymmetry_to_intensity(t2) == 2.0
        assert confirmation_asymmetry_to_intensity(t3) == 3.0
        assert confirmation_asymmetry_to_intensity(t4) == 4.0

    def test_negative_asymmetry_maps_to_zero(self):
        # Negative asymmetry means MORE updating on contradicting evidence
        # → not consistent with confirmation bias → intensity 0
        assert confirmation_asymmetry_to_intensity(-0.5) == 0.0

    def test_nan(self):
        assert math.isnan(confirmation_asymmetry_to_intensity(None))


# ---------------------------------------------------------------------------
# overconfidence_gap_to_intensity
# ---------------------------------------------------------------------------

class TestOverconfidenceGapToIntensity:
    def test_levels(self):
        t1, t2, t3, t4 = OVERCONFIDENCE_THRESHOLDS
        assert overconfidence_gap_to_intensity(0.0) == 0.0
        assert overconfidence_gap_to_intensity(t1 + 0.001) == 1.0
        assert overconfidence_gap_to_intensity(t2) == 2.0
        assert overconfidence_gap_to_intensity(t3) == 3.0
        assert overconfidence_gap_to_intensity(t4) == 4.0

    def test_underconfidence_maps_to_zero(self):
        assert overconfidence_gap_to_intensity(-0.3) == 0.0

    def test_nan(self):
        assert math.isnan(overconfidence_gap_to_intensity(None))


# ---------------------------------------------------------------------------
# add_intensity_columns
# ---------------------------------------------------------------------------

class TestAddIntensityColumns:
    def _make_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "experiment": ["synthetic/overconfidence_demo"] * 3,
            "participant": ["p001"] * 3,
            "bias_overconfidence": [1.0, 0.0, float("nan")],
            "overconfidence_gap_raw": [0.25, 0.05, float("nan")],
        })

    def test_intensity_col_added(self):
        df = self._make_df()
        result = add_intensity_columns(df, {"overconfidence": "overconfidence_gap_raw"})
        assert "bias_overconfidence_intensity" in result.columns

    def test_valid_rows_have_intensity(self):
        df = self._make_df()
        result = add_intensity_columns(df, {"overconfidence": "overconfidence_gap_raw"})
        # Row 0: gap=0.25 → intensity 3
        assert result.loc[0, "bias_overconfidence_intensity"] == 3.0
        # Row 1: gap=0.05 → intensity 1 (0.05 >= t1=0.0, 0.05 < t2=0.10)
        # Wait: OVERCONFIDENCE_THRESHOLDS = (0.0, 0.10, 0.20, 0.35)
        # 0.05 >= 0.0 and < 0.10 → intensity 1
        assert result.loc[1, "bias_overconfidence_intensity"] == 1.0

    def test_nan_measurement_gives_nan_intensity(self):
        df = self._make_df()
        result = add_intensity_columns(df, {"overconfidence": "overconfidence_gap_raw"})
        assert math.isnan(result.loc[2, "bias_overconfidence_intensity"])

    def test_missing_measurement_col_gives_all_nan(self):
        df = self._make_df()
        result = add_intensity_columns(df, {"overconfidence": "nonexistent_col"})
        assert result["bias_overconfidence_intensity"].isna().all()

    def test_all_biases_added(self):
        df = pd.DataFrame({"experiment": ["x"], "participant": ["p"]})
        result = add_intensity_columns(df)
        for bias in ["anchoring", "framing", "confirmation", "overconfidence"]:
            assert f"bias_{bias}_intensity" in result.columns


# ---------------------------------------------------------------------------
# add_intensity_from_dict
# ---------------------------------------------------------------------------

class TestAddIntensityFromDict:
    def test_basic(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        measurements = {
            "anchoring":     [0.5, 0.1, None],
            "framing":       [0.3, 0.0, 0.7],
            "confirmation":  [0.0, 0.3, 0.6],
            "overconfidence": [0.4, 0.0, 0.1],
        }
        result = add_intensity_from_dict(df, measurements)
        for bias in ["anchoring", "framing", "confirmation", "overconfidence"]:
            assert f"bias_{bias}_intensity" in result.columns

    def test_none_measurement_gives_nan(self):
        df = pd.DataFrame({"x": [1]})
        result = add_intensity_from_dict(df, {"anchoring": [None]})
        assert math.isnan(result.loc[0, "bias_anchoring_intensity"])

    def test_length_mismatch_raises(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(ValueError, match="Length mismatch"):
            add_intensity_from_dict(df, {"anchoring": [0.1, 0.2]})

    def test_empty_df(self):
        df = pd.DataFrame({"x": []})
        result = add_intensity_from_dict(df, {})
        for bias in ["anchoring", "framing", "confirmation", "overconfidence"]:
            assert f"bias_{bias}_intensity" in result.columns
            assert len(result[f"bias_{bias}_intensity"]) == 0


# ---------------------------------------------------------------------------
# get_threshold_documentation
# ---------------------------------------------------------------------------

class TestGetThresholdDocumentation:
    def test_returns_dataframe(self):
        doc = get_threshold_documentation()
        assert isinstance(doc, pd.DataFrame)
        assert "bias" in doc.columns
        assert "intensity" in doc.columns
        assert "condition" in doc.columns

    def test_five_levels_per_bias(self):
        doc = get_threshold_documentation()
        for bias in BIAS_INTENSITY_MAP:
            assert len(doc[doc["bias"] == bias]) == 5

    def test_all_biases_present(self):
        doc = get_threshold_documentation()
        for bias in ["anchoring", "framing", "confirmation", "overconfidence"]:
            assert bias in doc["bias"].values
