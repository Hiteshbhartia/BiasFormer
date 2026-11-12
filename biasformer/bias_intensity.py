"""
biasformer.bias_intensity
=========================
Converts bias measurements (continuous effect sizes) into the project's
agreed ordinal intensity scale.

Ordinal scale
-------------
0 – No measurable bias under the applicable operationalization
1 – Weak
2 – Moderate
3 – Strong
4 – Very strong

Design principles
-----------------
* Thresholds are EXPLICIT, DOCUMENTED, and SET A PRIORI from the literature
  and/or expert judgment — NOT data-derived.  This prevents data leakage
  if thresholds were learned from training data and then applied to val/test.

* Each bias uses its OWN threshold set because the measurements are on
  different scales with different statistical properties:
    - Anchoring effect: normalized [0, ∞) ratio
    - Framing effect:   probability difference [0, 1]
    - Confirmation:     belief-update asymmetry (unbounded)
    - Overconfidence:   confidence-accuracy gap (−1 to +1, normalized)

* If a continuous measurement is missing / unassessable, the intensity target
  is NaN — never forced to 0.

* Intensity is stored as float to allow NaN.

Scientific references for threshold choices
-------------------------------------------
Anchoring: Based on scale of anchoring effects observed in Tversky & Kahneman
  (1974) and Epley & Gilovich (2006). Threshold of 0.05 for weak effect is
  conservative; 0.60 for very strong captures the upper range.

Framing: Based on Kahneman & Tversky (1979) and Kühberger (1998) meta-analysis.
  Probability differences > 0.30 are considered strong in the literature.

Confirmation: Based on evidence-integration asymmetry observed in Nickerson
  (1998) and more recent computational studies. Asymmetry > 0.30 is large.

Overconfidence: Based on calibration literature (Lichtenstein, Fischhoff &
  Phillips, 1982). A gap > 0.20 is considered substantial overconfidence.

Usage example
-------------
    from biasformer.bias_intensity import (
        anchoring_effect_to_intensity,
        framing_effect_to_intensity,
        confirmation_asymmetry_to_intensity,
        overconfidence_gap_to_intensity,
        add_intensity_columns,
    )

    df_with_intensity = add_intensity_columns(labeled_df, measurement_cols)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Threshold definitions — one per bias
# ---------------------------------------------------------------------------

#: Anchoring effect thresholds.
#: effect = |D_anchor − D_neutral| / (|A − D_neutral| + ε)
ANCHORING_THRESHOLDS: tuple[float, float, float, float] = (0.05, 0.20, 0.40, 0.60)

#: Framing effect thresholds.
#: effect = |P(choice|gain) − P(choice|loss)|
FRAMING_THRESHOLDS: tuple[float, float, float, float] = (0.05, 0.15, 0.30, 0.50)

#: Confirmation asymmetry thresholds.
#: asymmetry = mean_update_supporting − mean_update_contradicting
CONFIRMATION_THRESHOLDS: tuple[float, float, float, float] = (0.05, 0.15, 0.30, 0.50)

#: Overconfidence gap thresholds.
#: gap = normalized_confidence − normalized_accuracy
#: t1 is set to a small positive value so that an exact gap of 0.0
#: maps to intensity 0 (no overconfidence), not intensity 1.
OVERCONFIDENCE_THRESHOLDS: tuple[float, float, float, float] = (1e-6, 0.10, 0.20, 0.35)

#: Optimism (valence-asymmetric learning) thresholds on A = (α+ − α−)/(α+ + α−).
#: 0.10 / 0.30 / 0.60 correspond to α+/α− ratios of 1.22 / 1.86 / 4.
OPTIMISM_THRESHOLDS: tuple[float, float, float, float] = (1e-9, 0.10, 0.30, 0.60)

#: Conjunction/disjunction fallacy thresholds on the mean extension-rule
#: excess in probability units (5 / 10 / 20 percentage points).
CONJUNCTION_THRESHOLDS: tuple[float, float, float, float] = (1e-9, 0.05, 0.10, 0.20)

#: Confirmation bias in learning with complete feedback (real data), on
#: A = (α_CON − α_DIS)/(α_CON + α_DIS); same ratio scale as optimism.
CONFIRMATION_LEARNING_THRESHOLDS: tuple[float, float, float, float] = (1e-9, 0.10, 0.30, 0.60)

#: Recency (population-level only; kept for completeness) on P(follow late) − 0.5.
RECENCY_THRESHOLDS: tuple[float, float, float, float] = (1e-9, 0.10, 0.20, 0.35)


# ---------------------------------------------------------------------------
# Core conversion function
# ---------------------------------------------------------------------------

def continuous_to_ordinal(
    value: float | None,
    thresholds: tuple[float, float, float, float],
) -> float:
    """Convert a continuous bias measurement to an ordinal intensity score.

    Parameters
    ----------
    value:
        The continuous measurement. NaN or None → returns NaN.
    thresholds:
        A 4-tuple (t1, t2, t3, t4) defining the boundaries between
        ordinal levels:
            value < t1        → 0 (no bias)
            t1 ≤ value < t2   → 1 (weak)
            t2 ≤ value < t3   → 2 (moderate)
            t3 ≤ value < t4   → 3 (strong)
            value ≥ t4        → 4 (very strong)

    Returns
    -------
    float (0.0–4.0) or NaN.
    """
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return float("nan")

    t1, t2, t3, t4 = thresholds
    if not (t1 <= t2 <= t3 <= t4):
        raise ValueError(
            f"Thresholds must be non-decreasing: got {thresholds}"
        )

    v = float(value)
    if v < t1:
        return 0.0
    elif v < t2:
        return 1.0
    elif v < t3:
        return 2.0
    elif v < t4:
        return 3.0
    else:
        return 4.0


# ---------------------------------------------------------------------------
# Per-bias converters
# ---------------------------------------------------------------------------

def anchoring_effect_to_intensity(effect: float | None) -> float:
    """Convert anchoring effect magnitude to ordinal intensity.

    The input is the normalized anchoring effect:
        effect = |D_anchor − D_neutral| / (|A − D_neutral| + ε)

    This is a non-negative value. Only the magnitude matters; direction
    (toward or away from anchor) is captured by the binary label.
    """
    if effect is None:
        return float("nan")
    return continuous_to_ordinal(abs(float(effect)), ANCHORING_THRESHOLDS)


def framing_effect_to_intensity(effect: float | None) -> float:
    """Convert framing effect probability difference to ordinal intensity.

    The input is:
        effect = |P(choice|gain) − P(choice|loss)|

    Values are in [0, 1] by definition.
    """
    if effect is None:
        return float("nan")
    return continuous_to_ordinal(float(effect), FRAMING_THRESHOLDS)


def confirmation_asymmetry_to_intensity(asymmetry: float | None) -> float:
    """Convert synthetic evidence-update asymmetry to ordinal intensity.

    For real complete-feedback learning use
    ``confirmation_learning_asymmetry_to_intensity`` instead.

    Confirmation bias is present when asymmetry > 0 (more updating on
    supporting evidence). We use the raw (signed) value; negative values
    (more updating on contradicting evidence) map to 0.

    The intensity captures the DEGREE of confirmatory processing, not
    Bayesian vs. anti-Bayesian updating.
    """
    if asymmetry is None:
        return float("nan")
    # Only positive asymmetry counts; clamp negatives to 0
    a = max(0.0, float(asymmetry))
    return continuous_to_ordinal(a, CONFIRMATION_THRESHOLDS)


def confirmation_learning_asymmetry_to_intensity(asymmetry: float | None) -> float:
    """Real learning-rate ratio A; never use evidence-update cut points."""
    if asymmetry is None or not np.isfinite(asymmetry):
        return float("nan")
    return continuous_to_ordinal(max(0.0, float(asymmetry)), CONFIRMATION_LEARNING_THRESHOLDS)


def overconfidence_gap_to_intensity(gap: float | None) -> float:
    """Convert overconfidence gap to ordinal intensity.

    gap = normalized_confidence − normalized_accuracy.

    Only positive gaps (overconfidence) are assigned non-zero intensity;
    negative gaps (underconfidence) map to 0.
    """
    if gap is None:
        return float("nan")
    g = max(0.0, float(gap))
    return continuous_to_ordinal(g, OVERCONFIDENCE_THRESHOLDS)


# ---------------------------------------------------------------------------
# Convenience mapping
# ---------------------------------------------------------------------------

#: Maps bias name → (intensity converter, threshold tuple)
BIAS_INTENSITY_MAP: dict[str, tuple[Any, tuple]] = {
    "anchoring":     (anchoring_effect_to_intensity,      ANCHORING_THRESHOLDS),
    "framing":       (framing_effect_to_intensity,        FRAMING_THRESHOLDS),
    "confirmation":  (confirmation_asymmetry_to_intensity, CONFIRMATION_THRESHOLDS),
    "overconfidence": (overconfidence_gap_to_intensity,    OVERCONFIDENCE_THRESHOLDS),
}

# Explicit real-data mapping; BIAS_INTENSITY_MAP remains the synthetic demo API.
REAL_BIAS_INTENSITY_MAP: dict[str, tuple[Any, tuple]] = {
    "confirmation": (confirmation_learning_asymmetry_to_intensity, CONFIRMATION_LEARNING_THRESHOLDS),
}


# ---------------------------------------------------------------------------
# Column-level helpers
# ---------------------------------------------------------------------------

#: Names of the raw continuous measurement columns expected (or computed) per
#: bias. These are intermediate columns produced by the labeling pipeline when
#: available; they may not exist for unassessable experiments.
MEASUREMENT_COL_DEFAULTS: dict[str, str] = {
    "anchoring":     "anchoring_effect_raw",
    "framing":       "framing_effect_raw",
    "confirmation":  "confirmation_asymmetry_raw",
    "overconfidence": "overconfidence_gap_raw",
}


def add_intensity_columns(
    df: pd.DataFrame,
    measurement_cols: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Add ordinal intensity columns to a labeled DataFrame.

    Parameters
    ----------
    df:
        DataFrame with bias label columns (bias_anchoring, etc.).
        May optionally have continuous measurement columns.
    measurement_cols:
        Map from bias name to the column name containing the raw
        continuous measurement.  If None, uses ``MEASUREMENT_COL_DEFAULTS``.
        When a measurement column is absent, intensity is NaN for that bias.

    Returns
    -------
    DataFrame with ``bias_{name}_intensity`` columns added.
    """
    if measurement_cols is None:
        measurement_cols = MEASUREMENT_COL_DEFAULTS

    out = df.copy()
    converters = {
        "anchoring":     anchoring_effect_to_intensity,
        "framing":       framing_effect_to_intensity,
        "confirmation":  confirmation_asymmetry_to_intensity,
        "overconfidence": overconfidence_gap_to_intensity,
    }

    for bias_name, converter in converters.items():
        intensity_col = f"bias_{bias_name}_intensity"
        meas_col = measurement_cols.get(bias_name)

        if meas_col and meas_col in df.columns:
            out[intensity_col] = df[meas_col].apply(
                lambda v: converter(v if pd.notna(v) else None)
            )
            logger.debug(
                "Intensity column '%s' computed from '%s'.", intensity_col, meas_col
            )
        else:
            # No measurement column available; intensity is unassessable
            out[intensity_col] = float("nan")
            logger.debug(
                "Intensity column '%s' set to NaN (no measurement column '%s').",
                intensity_col, meas_col,
            )

    return out


def add_intensity_from_dict(
    df: pd.DataFrame,
    bias_measurements: dict[str, list[float | None]],
) -> pd.DataFrame:
    """Add intensity columns from a dict of pre-computed measurements.

    Parameters
    ----------
    df:
        DataFrame to augment.
    bias_measurements:
        Dict mapping bias name → list of continuous measurements (one per row).
        Use None/NaN for missing values.

    Returns
    -------
    DataFrame with intensity columns added.
    """
    if len(df) == 0:
        out = df.copy()
        for bias_name in BIAS_INTENSITY_MAP:
            out[f"bias_{bias_name}_intensity"] = float("nan")
        return out

    converters = {
        "anchoring":     anchoring_effect_to_intensity,
        "framing":       framing_effect_to_intensity,
        "confirmation":  confirmation_asymmetry_to_intensity,
        "overconfidence": overconfidence_gap_to_intensity,
    }

    out = df.copy()
    for bias_name, converter in converters.items():
        intensity_col = f"bias_{bias_name}_intensity"
        measurements = bias_measurements.get(bias_name)
        if measurements is None:
            out[intensity_col] = float("nan")
        elif len(measurements) != len(df):
            raise ValueError(
                f"Length mismatch for bias '{bias_name}': "
                f"got {len(measurements)} measurements for {len(df)} rows."
            )
        else:
            out[intensity_col] = [converter(m) for m in measurements]

    return out


def get_threshold_documentation(source: str = "synthetic") -> pd.DataFrame:
    """Return a DataFrame documenting all intensity thresholds.

    ``source="real"`` documents real learning-rate mappings. The default
    preserves the synthetic demo's evidence-update measurement.
    """
    rows = []
    if source not in ("synthetic", "real"):
        raise ValueError("source must be 'synthetic' or 'real'")
    mapping = REAL_BIAS_INTENSITY_MAP if source == "real" else BIAS_INTENSITY_MAP
    for bias_name, (_, thresholds) in mapping.items():
        t1, t2, t3, t4 = thresholds
        rows.extend([
            {"bias": bias_name, "intensity": 0, "label": "None",
             "condition": f"value < {t1}"},
            {"bias": bias_name, "intensity": 1, "label": "Weak",
             "condition": f"{t1} ≤ value < {t2}"},
            {"bias": bias_name, "intensity": 2, "label": "Moderate",
             "condition": f"{t2} ≤ value < {t3}"},
            {"bias": bias_name, "intensity": 3, "label": "Strong",
             "condition": f"{t3} ≤ value < {t4}"},
            {"bias": bias_name, "intensity": 4, "label": "Very strong",
             "condition": f"value ≥ {t4}"},
        ])
    return pd.DataFrame(rows).assign(intensity_source=source)
