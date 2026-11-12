"""
biasformer.bias_labels
======================
Scientifically defensible operationalizations of four cognitive biases.

Biases supported
----------------
1. Anchoring        – decisions pulled toward an initial reference value
2. Framing effect   – choices differ between gain- and loss-framed equivalents
3. Confirmation     – asymmetric use of supporting vs. contradicting evidence
4. Overconfidence   – stated confidence exceeds calibrated accuracy

Label schema (per row)
----------------------
bias_anchoring          : float – 0 (absent), 1 (present), NaN (unassessable)
bias_framing            : float – same
bias_confirmation       : float – same
bias_overconfidence     : float – same
bias_label_source       : str   – "controlled_experiment" | "annotation" |
                                   "operationalized" | "unassessable"
bias_label_valid        : bool  – True iff ≥1 bias column is not NaN
bias_assessment_status  : str   – human-readable provenance note
bias_label_reason       : str   – per-row reason string

CRITICAL SCIENTIFIC NOTE
------------------------
A bias label is assigned ONLY when the experimental design supports the
specific operationalization (e.g., anchor condition exists for anchoring,
gain/loss frames exist for framing). An unusual or suboptimal choice alone
NEVER constitutes evidence of a bias. Unassessable labels remain NaN rather
than being treated as negatives.

Integration note
----------------
Pass the trial-level DataFrame produced by Person 1's ``run_pipeline.py``
(columns: experiment, participant, trial_index, instruction, state, options,
previous_action, previous_outcome, current_decision, outcome) plus any
experiment-level condition metadata to ``label_trials()``.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Bias names / column names – single source of truth
# ---------------------------------------------------------------------------

BIAS_NAMES: list[str] = [
    "anchoring",
    "framing",
    "confirmation",
    "overconfidence",
]

BIAS_LABEL_COLS: list[str] = [f"bias_{b}" for b in BIAS_NAMES]
BIAS_INTENSITY_COLS: list[str] = [f"bias_{b}_intensity" for b in BIAS_NAMES]

PROVENANCE_COLS: list[str] = [
    "bias_label_source",
    "bias_label_valid",
    "bias_assessment_status",
    "bias_label_reason",
]

ALL_BIAS_COLS: list[str] = BIAS_LABEL_COLS + PROVENANCE_COLS

# ---------------------------------------------------------------------------
# Experiment-level metadata describing which conditions are present.
# This is the authoritative record of what each experiment supports.
# ---------------------------------------------------------------------------

#: Map experiment name → dict describing which bias conditions are available
#: and which operationalization applies.
#:
#: Keys used by the labeling functions:
#:   "has_anchor_condition"    : bool
#:   "anchor_col"              : str or None – column with the anchor value
#:   "neutral_col"             : str or None – column with the neutral-cond value
#:   "decision_col"            : str         – column with the participant decision
#:   "has_frame_condition"     : bool
#:   "gain_frame_label"        : Any         – value indicating gain frame
#:   "loss_frame_label"        : Any         – value indicating loss frame
#:   "frame_col"               : str or None
#:   "choice_col"              : str or None
#:   "has_evidence_conditions" : bool
#:   "has_confidence_col"      : bool
#:   "confidence_col"          : str or None
#:   "accuracy_col"            : str or None
#:
#: When a real experiment has been hand-verified as supporting a condition,
#: update this dict. The Psych-101 experiments in the 7-experiment subset
#: do NOT expose the above columns in the standard schema produced by Person 1,
#: so all real-data entries default to unassessable. The labeling functions
#: will explicitly mark those rows as such.

EXPERIMENT_CONDITION_METADATA: dict[str, dict[str, Any]] = {
    # ---- Psych-101 real experiments (all unassessable from current schema) ----
    "jansen2021dunningkruger/exp1.csv": {
        "description": "Grammar judgement with pre/post self-assessment (Dunning-Kruger; Jansen, Rafferty & Griffiths 2021)",
        "has_anchor_condition": False,
        "has_frame_condition": False,
        "has_evidence_conditions": False,
        # Overconfidence IS assessable at the PARTICIPANT level, but not from
        # Person 1's per-trial rows: the transcript has the self-estimates but
        # no correctness, which comes from the authors' official answer key.
        # See biasformer/psych101_overconfidence.py and
        # scripts/build_real_bias_dataset.py.  The generic per-trial path
        # therefore keeps this experiment unassessable.
        "has_confidence_col": False,
        "confidence_col": None,
        "accuracy_col": None,
        "note": (
            "Overconfidence operationalized at participant level by "
            "biasformer.psych101_overconfidence (post-test estimated score "
            "vs. score from the official OSF answer key)."
        ),
        "real_data_module": "biasformer.psych101_overconfidence",
    },
    "peterson2021using/exp1.csv": {
        "description": "choices13k risky choice between two gambles, with/without outcome feedback (Peterson et al. 2021)",
        "has_anchor_condition": False,
        "has_frame_condition": False,
        "has_evidence_conditions": False,
        "has_confidence_col": False,
        "confidence_col": None,
        "accuracy_col": None,
    },
    "wulff2018description/exp1.csv": {
        "description": "Decisions from description: risky choice with stated probabilities (Wulff et al. 2018)",
        "has_anchor_condition": False,
        "has_frame_condition": False,
        "has_evidence_conditions": False,
        "has_confidence_col": False,
        "confidence_col": None,
        "accuracy_col": None,
    },
    "wulff2018sampling/exp1.csv": {
        "description": "Decisions from experience: sampling then choosing (Wulff et al. 2018)",
        "has_anchor_condition": False,
        "has_frame_condition": False,
        "has_evidence_conditions": False,
        "has_confidence_col": False,
        "confidence_col": None,
        "accuracy_col": None,
    },
    "frey2017risk/exp1.csv": {
        "description": "Balloon Analogue Risk Task (Frey et al. 2017, Basel-Berlin Risk Study)",
        "has_anchor_condition": False,
        "has_frame_condition": False,
        "has_evidence_conditions": False,
        "has_confidence_col": False,
        "confidence_col": None,
        "accuracy_col": None,
    },
    "frey2017cct/exp1.csv": {
        "description": "Columbia Card Task – affective risk taking",
        "has_anchor_condition": False,
        "has_frame_condition": False,
        "has_evidence_conditions": False,
        "has_confidence_col": False,
        "confidence_col": None,
        "accuracy_col": None,
    },
    "ruggeri2022globalizability/exp1.csv": {
        "description": "Intertemporal choice (Ruggeri et al. 2022, globalizability of temporal discounting)",
        "has_anchor_condition": False,
        "has_frame_condition": False,
        "has_evidence_conditions": False,
        "has_confidence_col": False,
        "confidence_col": None,
        "accuracy_col": None,
    },
    # ---- Synthetic / demo experiment (fully labeled) ----
    "synthetic/anchoring_demo": {
        "description": "Synthetic anchoring experiment with anchor and neutral conditions",
        "has_anchor_condition": True,
        "anchor_col": "anchor_value",
        "neutral_col": "neutral_value",
        "decision_col": "decision_value",
        "has_frame_condition": False,
        "has_evidence_conditions": False,
        "has_confidence_col": False,
        "confidence_col": None,
        "accuracy_col": None,
    },
    "synthetic/framing_demo": {
        "description": "Synthetic framing experiment with gain and loss conditions",
        "has_anchor_condition": False,
        "has_frame_condition": True,
        "frame_col": "frame_condition",
        "choice_col": "risky_choice",
        "gain_frame_label": "gain",
        "loss_frame_label": "loss",
        "has_evidence_conditions": False,
        "has_confidence_col": False,
        "confidence_col": None,
        "accuracy_col": None,
    },
    "synthetic/confirmation_demo": {
        "description": "Synthetic confirmation-bias experiment with supporting/contradicting evidence",
        "has_anchor_condition": False,
        "has_frame_condition": False,
        "has_evidence_conditions": True,
        "evidence_strength_col": "evidence_strength",
        "evidence_direction_col": "evidence_direction",  # 'supporting' | 'contradicting'
        "prior_belief_col": "prior_belief",
        "belief_update_col": "belief_update",
        "has_confidence_col": False,
        "confidence_col": None,
        "accuracy_col": None,
    },
    "synthetic/overconfidence_demo": {
        "description": "Synthetic overconfidence experiment with stated confidence and accuracy",
        "has_anchor_condition": False,
        "has_frame_condition": False,
        "has_evidence_conditions": False,
        "has_confidence_col": True,
        "confidence_col": "stated_confidence",
        "accuracy_col": "correct",
    },
}


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _nan_label() -> float:
    """Return NaN as a float (used for unassessable bias labels)."""
    return float("nan")


def _check_required_cols(df: pd.DataFrame, required: list[str], context: str) -> list[str]:
    """Return list of missing columns; log a warning if any are missing."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.warning("[%s] Missing columns: %s – bias will be unassessable.", context, missing)
    return missing


def _safe_float(val: Any) -> float | None:
    """Convert val to float, returning None on failure."""
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Anchoring operationalization
# ---------------------------------------------------------------------------

def _compute_anchoring_effect(
    decision: float,
    anchor: float,
    neutral: float,
    epsilon: float = 1e-9,
) -> float | None:
    """Compute normalized anchoring effect for a single trial.

    Formula:
        anchoring_effect = |D_anchor − D_neutral| / (|A − D_neutral| + ε)

    where D_anchor is the decision in the anchor condition, D_neutral is the
    decision in the matched neutral condition, and A is the anchor value.

    Returns None when inputs are invalid (non-numeric, incompatible scales,
    zero denominator below epsilon, etc.).

    Scientific rationale
    --------------------
    The formula measures how much the anchor "pulls" the decision relative to
    the distance between the anchor and neutral decision. A value of 0 means no
    anchoring effect; 1 means the decision moved exactly to the anchor.
    Values > 1 are possible (over-adjustment) and are capped at 1 by callers
    when appropriate to the experimental design.
    """
    d = _safe_float(decision)
    a = _safe_float(anchor)
    n = _safe_float(neutral)
    if d is None or a is None or n is None:
        return None
    denom = abs(a - n) + epsilon
    if denom < epsilon * 10:
        # Anchor and neutral decisions are essentially the same; no contrast
        return None
    return abs(d - n) / denom


def label_anchoring_single_trial(
    row: pd.Series,
    meta: dict[str, Any],
    threshold: float = 0.10,
) -> tuple[float, str]:
    """Label one trial for anchoring bias.

    Parameters
    ----------
    row:
        A single trial row with extra columns injected by the experiment
        condition metadata (anchor_value, neutral_value, decision_value).
    meta:
        Condition metadata dict for this experiment.
    threshold:
        Minimum normalized anchoring effect to be labelled as biased.

    Returns
    -------
    label : float – 0.0, 1.0, or NaN
    reason : str
    """
    if not meta.get("has_anchor_condition", False):
        return _nan_label(), "no_anchor_condition_in_experiment"

    required = [
        meta.get("anchor_col", "anchor_value"),
        meta.get("neutral_col", "neutral_value"),
        meta.get("decision_col", "decision_value"),
    ]
    for col in required:
        if col not in row.index:
            return _nan_label(), f"missing_column:{col}"

    anchor = _safe_float(row[meta.get("anchor_col", "anchor_value")])
    neutral = _safe_float(row[meta.get("neutral_col", "neutral_value")])
    decision = _safe_float(row[meta.get("decision_col", "decision_value")])

    if anchor is None or neutral is None or decision is None:
        return _nan_label(), "non_numeric_values"

    effect = _compute_anchoring_effect(decision, anchor, neutral)
    if effect is None:
        return _nan_label(), "incomparable_anchor_neutral"

    label = 1.0 if effect >= threshold else 0.0
    return label, f"anchoring_effect={effect:.4f},threshold={threshold}"


def label_anchoring(
    df: pd.DataFrame,
    meta: dict[str, Any],
    threshold: float = 0.10,
) -> pd.DataFrame:
    """Apply anchoring labeling to a DataFrame with condition columns.

    Expects columns defined in ``meta['anchor_col']``, ``meta['neutral_col']``,
    ``meta['decision_col']`` when ``meta['has_anchor_condition']`` is True.
    """
    labels, reasons = [], []
    for _, row in df.iterrows():
        lbl, rsn = label_anchoring_single_trial(row, meta, threshold)
        labels.append(lbl)
        reasons.append(rsn)
    out = df.copy()
    out["bias_anchoring"] = labels
    out["_anchoring_reason"] = reasons
    return out


# ---------------------------------------------------------------------------
# Framing effect operationalization
# ---------------------------------------------------------------------------

def compute_framing_effect_group(
    choices: pd.Series,
    frames: pd.Series,
    gain_label: Any = "gain",
    loss_label: Any = "loss",
    min_n_per_frame: int = 5,
) -> dict[str, Any]:
    """Compute framing effect across a group of trials.

    The framing effect is estimated as:
        framing_effect = |P(risky_choice | gain_frame) − P(risky_choice | loss_frame)|

    where choices are binary (1 = risky, 0 = safe) and frames are categorical.

    Parameters
    ----------
    choices:
        Binary Series (0/1) indicating whether the risky option was chosen.
    frames:
        Categorical Series indicating the frame condition.
    gain_label, loss_label:
        Labels used to identify the gain and loss frame conditions.
    min_n_per_frame:
        Minimum number of observations per frame required to compute the effect.
        Returns NaN when either frame has fewer observations.

    Returns
    -------
    dict with keys:
        effect    : float or NaN – estimated framing effect
        p_gain    : float or NaN – P(risky | gain)
        p_loss    : float or NaN – P(risky | loss)
        n_gain    : int
        n_loss    : int
        valid     : bool
        reason    : str
    """
    gain_mask = frames == gain_label
    loss_mask = frames == loss_label

    n_gain = int(gain_mask.sum())
    n_loss = int(loss_mask.sum())

    if n_gain < min_n_per_frame:
        return {"effect": np.nan, "p_gain": np.nan, "p_loss": np.nan,
                "n_gain": n_gain, "n_loss": n_loss, "valid": False,
                "reason": f"insufficient_gain_trials:{n_gain}<{min_n_per_frame}"}
    if n_loss < min_n_per_frame:
        return {"effect": np.nan, "p_gain": np.nan, "p_loss": np.nan,
                "n_gain": n_gain, "n_loss": n_loss, "valid": False,
                "reason": f"insufficient_loss_trials:{n_loss}<{min_n_per_frame}"}

    gain_choices = choices[gain_mask]
    loss_choices = choices[loss_mask]

    # Validate that choices are binary
    for grp_name, grp in [("gain", gain_choices), ("loss", loss_choices)]:
        unique_vals = grp.dropna().unique()
        if not set(unique_vals).issubset({0, 1, 0.0, 1.0}):
            return {"effect": np.nan, "p_gain": np.nan, "p_loss": np.nan,
                    "n_gain": n_gain, "n_loss": n_loss, "valid": False,
                    "reason": f"non_binary_choices_in_{grp_name}_frame"}

    p_gain = float(gain_choices.mean())
    p_loss = float(loss_choices.mean())
    effect = abs(p_gain - p_loss)
    return {
        "effect": effect,
        "p_gain": p_gain,
        "p_loss": p_loss,
        "n_gain": n_gain,
        "n_loss": n_loss,
        "valid": True,
        "reason": f"framing_effect={effect:.4f},p_gain={p_gain:.3f},p_loss={p_loss:.3f}",
    }


def label_framing(
    df: pd.DataFrame,
    meta: dict[str, Any],
    threshold: float = 0.10,
    min_n_per_frame: int = 5,
) -> pd.DataFrame:
    """Label rows for framing-effect bias.

    Framing is a GROUP-LEVEL phenomenon: a single trial cannot be labeled in
    isolation. The effect is computed at the participant level first. When
    per-participant data are insufficient (< min_n_per_frame per frame), the
    function falls back to experiment-level aggregation across all participants
    sharing the same experimental design.  Each row receives the label from
    the finest available aggregation level.

    When the experiment does not have a frame condition or all aggregation
    levels have insufficient data, all rows are labeled NaN.
    """
    if not meta.get("has_frame_condition", False):
        out = df.copy()
        out["bias_framing"] = _nan_label()
        out["_framing_reason"] = "no_frame_condition_in_experiment"
        return out

    frame_col = meta.get("frame_col", "frame_condition")
    choice_col = meta.get("choice_col", "risky_choice")
    gain_label = meta.get("gain_frame_label", "gain")
    loss_label = meta.get("loss_frame_label", "loss")

    missing = _check_required_cols(df, [frame_col, choice_col], "framing")
    if missing:
        out = df.copy()
        out["bias_framing"] = _nan_label()
        out["_framing_reason"] = f"missing_columns:{missing}"
        return out

    labels: list[float] = []
    reasons: list[str] = []

    # ---- Experiment-level fallback result ----
    exp_result = compute_framing_effect_group(
        df[choice_col], df[frame_col],
        gain_label=gain_label, loss_label=loss_label,
        min_n_per_frame=min_n_per_frame,
    )

    # ---- Per-participant results ----
    groups = df.groupby("participant") if "participant" in df.columns else [("all", df)]
    group_results: dict[Any, dict] = {}
    for participant, group in groups:
        result = compute_framing_effect_group(
            group[choice_col], group[frame_col],
            gain_label=gain_label, loss_label=loss_label,
            min_n_per_frame=min_n_per_frame,
        )
        group_results[participant] = result

    for _, row in df.iterrows():
        pid = row.get("participant", "all")
        result = group_results.get(pid, {"effect": np.nan, "valid": False,
                                         "reason": "no_result"})
        # Fall back to experiment-level when participant-level is insufficient
        if not result["valid"] and exp_result["valid"]:
            result = exp_result
            result = {**result, "reason": result["reason"] + ",aggregation=experiment_level"}

        if not result["valid"]:
            labels.append(_nan_label())
            reasons.append(result["reason"])
        else:
            effect = result["effect"]
            lbl = 1.0 if effect >= threshold else 0.0
            labels.append(lbl)
            reasons.append(result["reason"])

    out = df.copy()
    out["bias_framing"] = labels
    out["_framing_reason"] = reasons
    return out


# ---------------------------------------------------------------------------
# Confirmation bias operationalization
# ---------------------------------------------------------------------------

def compute_confirmation_asymmetry(
    belief_updates: pd.Series,
    evidence_directions: pd.Series,
    evidence_strengths: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute evidence-use asymmetry as a proxy for confirmation bias.

    Method
    ------
    For each trial, the participant's belief update is the change in belief
    (belief_update > 0 means updated toward the evidence).
    We compare the mean update when evidence supports the prior belief vs.
    when it contradicts it:

        asymmetry = mean(update | supporting) − mean(update | contradicting)

    A positive asymmetry means the participant updated MORE on supporting
    evidence than on contradicting evidence, consistent with confirmation bias.

    If evidence_strengths are provided, we control for strength by using
    residualized updates (update / strength), avoiding spurious asymmetry
    from differential evidence quality.

    Parameters
    ----------
    belief_updates:
        Numeric Series of belief changes per trial.
    evidence_directions:
        Categorical Series: 'supporting' or 'contradicting'.
    evidence_strengths:
        Optional numeric Series of evidence quality/strength.

    Returns
    -------
    dict with keys:
        asymmetry   : float or NaN
        mean_support : float or NaN
        mean_contra  : float or NaN
        n_support   : int
        n_contra    : int
        valid       : bool
        reason      : str
    """
    support_mask = evidence_directions == "supporting"
    contra_mask = evidence_directions == "contradicting"
    n_support = int(support_mask.sum())
    n_contra = int(contra_mask.sum())

    MIN_N = 3
    if n_support < MIN_N or n_contra < MIN_N:
        return {
            "asymmetry": np.nan, "mean_support": np.nan, "mean_contra": np.nan,
            "n_support": n_support, "n_contra": n_contra, "valid": False,
            "reason": f"insufficient_trials:support={n_support},contra={n_contra},min={MIN_N}",
        }

    updates = belief_updates.copy().astype(float)
    if evidence_strengths is not None:
        strengths = evidence_strengths.astype(float)
        # Avoid division by zero
        strengths = strengths.replace(0, np.nan)
        updates = updates / strengths

    mean_support = float(updates[support_mask].mean())
    mean_contra = float(updates[contra_mask].mean())

    if not (np.isfinite(mean_support) and np.isfinite(mean_contra)):
        return {
            "asymmetry": np.nan, "mean_support": np.nan, "mean_contra": np.nan,
            "n_support": n_support, "n_contra": n_contra, "valid": False,
            "reason": "non_finite_mean_after_normalization",
        }

    asymmetry = mean_support - mean_contra
    return {
        "asymmetry": asymmetry,
        "mean_support": mean_support,
        "mean_contra": mean_contra,
        "n_support": n_support,
        "n_contra": n_contra,
        "valid": True,
        "reason": (
            f"asymmetry={asymmetry:.4f},"
            f"mean_support={mean_support:.3f},mean_contra={mean_contra:.3f}"
        ),
    }


def label_confirmation(
    df: pd.DataFrame,
    meta: dict[str, Any],
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Label rows for confirmation bias.

    Computed at participant level first; falls back to experiment-level
    aggregation when a participant has < 3 trials per evidence direction.
    Each row in the group gets the group label.
    """
    if not meta.get("has_evidence_conditions", False):
        out = df.copy()
        out["bias_confirmation"] = _nan_label()
        out["_confirmation_reason"] = "no_evidence_conditions_in_experiment"
        return out

    ed_col = meta.get("evidence_direction_col", "evidence_direction")
    bu_col = meta.get("belief_update_col", "belief_update")
    es_col = meta.get("evidence_strength_col", None)

    required = [ed_col, bu_col]
    missing = _check_required_cols(df, required, "confirmation")
    if missing:
        out = df.copy()
        out["bias_confirmation"] = _nan_label()
        out["_confirmation_reason"] = f"missing_columns:{missing}"
        return out

    labels: list[float] = []
    reasons: list[str] = []

    # ---- Experiment-level fallback result ----
    es_all = df[es_col] if (es_col and es_col in df.columns) else None
    exp_result = compute_confirmation_asymmetry(
        df[bu_col], df[ed_col], evidence_strengths=es_all,
    )

    groups = df.groupby("participant") if "participant" in df.columns else [("all", df)]
    group_results: dict[Any, dict] = {}
    for participant, group in groups:
        es = group[es_col] if (es_col and es_col in group.columns) else None
        result = compute_confirmation_asymmetry(
            group[bu_col], group[ed_col], evidence_strengths=es,
        )
        group_results[participant] = result

    for _, row in df.iterrows():
        pid = row.get("participant", "all")
        result = group_results.get(pid, {"asymmetry": np.nan, "valid": False,
                                         "reason": "no_result"})
        # Fall back to experiment-level when participant-level is insufficient
        if not result["valid"] and exp_result["valid"]:
            result = {**exp_result, "reason": exp_result["reason"] + ",aggregation=experiment_level"}

        if not result["valid"]:
            labels.append(_nan_label())
            reasons.append(result["reason"])
        else:
            asym = result["asymmetry"]
            lbl = 1.0 if asym >= threshold else 0.0
            labels.append(lbl)
            reasons.append(result["reason"])

    out = df.copy()
    out["bias_confirmation"] = labels
    out["_confirmation_reason"] = reasons
    return out


# ---------------------------------------------------------------------------
# Overconfidence operationalization
# ---------------------------------------------------------------------------

def compute_overconfidence_gap(
    confidence: float | None,
    accuracy: float | None,
    conf_scale: tuple[float, float] = (0.0, 1.0),
    acc_scale: tuple[float, float] = (0.0, 1.0),
) -> float | None:
    """Compute overconfidence gap for a single measurement.

    Formula
    -------
        overconfidence_gap = normalized_confidence − normalized_accuracy

    Both confidence and accuracy are normalized to [0, 1] before subtraction
    so they are on the same scale.

    A positive gap indicates overconfidence; negative indicates
    underconfidence.

    Parameters
    ----------
    confidence:
        Stated confidence value on the original scale.
    accuracy:
        Empirical accuracy value on the original scale.
    conf_scale:
        (min, max) of the confidence measurement instrument.
    acc_scale:
        (min, max) of the accuracy scale.

    Returns
    -------
    float gap or None if inputs are invalid.
    """
    if confidence is None or accuracy is None:
        return None
    c = _safe_float(confidence)
    a = _safe_float(accuracy)
    if c is None or a is None:
        return None

    c_min, c_max = conf_scale
    a_min, a_max = acc_scale

    c_range = c_max - c_min
    a_range = a_max - a_min

    if c_range <= 0 or a_range <= 0:
        logger.warning("Invalid scale range: conf_scale=%s, acc_scale=%s", conf_scale, acc_scale)
        return None

    c_norm = (c - c_min) / c_range
    a_norm = (a - a_min) / a_range

    # Clamp to [0, 1] to handle minor out-of-range values
    c_norm = max(0.0, min(1.0, c_norm))
    a_norm = max(0.0, min(1.0, a_norm))

    return c_norm - a_norm


def label_overconfidence_single_trial(
    row: pd.Series,
    meta: dict[str, Any],
    threshold: float = 0.0,
    conf_scale: tuple[float, float] = (0.0, 1.0),
    acc_scale: tuple[float, float] = (0.0, 1.0),
) -> tuple[float, str]:
    """Label one trial for overconfidence.

    Parameters
    ----------
    threshold:
        Minimum gap (after normalization) to be labelled as overconfident.
        Default 0.0 means ANY positive gap counts. Set higher (e.g. 0.05)
        to require meaningful overconfidence.

    Returns
    -------
    label : float – 0.0, 1.0, or NaN
    reason : str
    """
    if not meta.get("has_confidence_col", False):
        return _nan_label(), "no_confidence_data_in_experiment"

    conf_col = meta.get("confidence_col", "stated_confidence")
    acc_col = meta.get("accuracy_col", "correct")

    for col in [conf_col, acc_col]:
        if col not in row.index:
            return _nan_label(), f"missing_column:{col}"

    gap = compute_overconfidence_gap(
        row[conf_col], row[acc_col],
        conf_scale=conf_scale, acc_scale=acc_scale,
    )
    if gap is None:
        return _nan_label(), "invalid_confidence_or_accuracy_value"

    label = 1.0 if gap > threshold else 0.0
    return label, f"overconfidence_gap={gap:.4f},threshold={threshold}"


def label_overconfidence(
    df: pd.DataFrame,
    meta: dict[str, Any],
    threshold: float = 0.0,
    conf_scale: tuple[float, float] = (0.0, 1.0),
    acc_scale: tuple[float, float] = (0.0, 1.0),
) -> pd.DataFrame:
    """Apply overconfidence labeling to a DataFrame."""
    labels, reasons = [], []
    for _, row in df.iterrows():
        lbl, rsn = label_overconfidence_single_trial(
            row, meta, threshold=threshold,
            conf_scale=conf_scale, acc_scale=acc_scale,
        )
        labels.append(lbl)
        reasons.append(rsn)
    out = df.copy()
    out["bias_overconfidence"] = labels
    out["_overconfidence_reason"] = reasons
    return out


# ---------------------------------------------------------------------------
# Master label function
# ---------------------------------------------------------------------------

def label_trials(
    df: pd.DataFrame,
    experiment_name: str,
    condition_metadata: dict[str, dict] | None = None,
    anchoring_threshold: float = 0.10,
    framing_threshold: float = 0.10,
    confirmation_threshold: float = 0.05,
    overconfidence_threshold: float = 0.0,
    conf_scale: tuple[float, float] = (0.0, 1.0),
    acc_scale: tuple[float, float] = (0.0, 1.0),
    label_source: str = "operationalized",
) -> pd.DataFrame:
    """Apply all four bias labels to a DataFrame of trials from one experiment.

    This is the primary integration point. Pass the slice of Person 1's output
    belonging to a single experiment, along with its condition metadata.

    Parameters
    ----------
    df:
        Trial-level DataFrame (Person 1's schema + any extra condition columns).
    experiment_name:
        Key into ``condition_metadata``.
    condition_metadata:
        Override the default ``EXPERIMENT_CONDITION_METADATA``. If None, uses
        the module-level default.
    label_source:
        String recorded in ``bias_label_source`` column. Set to
        "controlled_experiment" for ground-truth manipulations, "annotation"
        for expert labels, "operationalized" for formula-derived labels, or
        "unassessable" when nothing can be determined.

    Returns
    -------
    DataFrame with all bias label columns added.
    """
    if condition_metadata is None:
        condition_metadata = EXPERIMENT_CONDITION_METADATA

    meta = condition_metadata.get(experiment_name, {})
    if not meta:
        logger.warning(
            "No condition metadata found for experiment '%s'. "
            "All biases will be unassessable.", experiment_name,
        )
        meta = {}

    out = df.copy()

    # ---- Apply each bias labeler ----
    out = label_anchoring(out, meta, threshold=anchoring_threshold)
    out = label_framing(out, meta, threshold=framing_threshold)
    out = label_confirmation(out, meta, threshold=confirmation_threshold)
    out = label_overconfidence(
        out, meta, threshold=overconfidence_threshold,
        conf_scale=conf_scale, acc_scale=acc_scale,
    )

    # ---- Provenance fields ----
    any_assessable = out[BIAS_LABEL_COLS].notna().any(axis=1)
    out["bias_label_valid"] = any_assessable
    out["bias_label_source"] = np.where(any_assessable, label_source, "unassessable")

    # Compose assessment status — build per-row by concatenating per-bias reason strings
    reason_cols = [c for c in out.columns if c.startswith("_") and c.endswith("_reason")]
    if reason_cols:
        bias_short_names = [
            c.lstrip("_").replace("_reason", "") for c in reason_cols
        ]
        def _make_status(row):
            parts = [
                f"{name}:{row[col]}"
                for name, col in zip(bias_short_names, reason_cols)
                if col in row.index
            ]
            return " | ".join(parts)
        out["bias_assessment_status"] = out.apply(_make_status, axis=1)
    else:
        out["bias_assessment_status"] = "no_assessment"

    # Collapse per-bias reason columns into a single reason field
    if reason_cols:
        out["bias_label_reason"] = out[reason_cols].apply(
            lambda row: " | ".join(str(v) for v in row.values), axis=1
        )
        out.drop(columns=reason_cols, inplace=True)
    else:
        out["bias_label_reason"] = "no_assessment"

    return out


def label_all_experiments(
    trial_df: pd.DataFrame,
    condition_metadata: dict[str, dict] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Apply ``label_trials`` to every experiment in ``trial_df``.

    Parameters
    ----------
    trial_df:
        Full trial DataFrame (Person 1's output, all experiments merged).
    condition_metadata:
        Optional override for ``EXPERIMENT_CONDITION_METADATA``.
    **kwargs:
        Passed through to ``label_trials``.

    Returns
    -------
    DataFrame with bias columns appended; original rows preserved.
    """
    parts: list[pd.DataFrame] = []
    for exp_name, group in trial_df.groupby("experiment"):
        labeled = label_trials(
            group.copy(),
            experiment_name=str(exp_name),
            condition_metadata=condition_metadata,
            **kwargs,
        )
        parts.append(labeled)

    result = pd.concat(parts, ignore_index=True)

    # Summary report
    for bias_col in BIAS_LABEL_COLS:
        n_labeled = result[bias_col].notna().sum()
        n_positive = (result[bias_col] == 1.0).sum()
        n_negative = (result[bias_col] == 0.0).sum()
        n_unassessable = result[bias_col].isna().sum()
        logger.info(
            "%s: labeled=%d (pos=%d, neg=%d), unassessable=%d",
            bias_col, n_labeled, n_positive, n_negative, n_unassessable,
        )

    return result


def get_labeling_report(labeled_df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary DataFrame of label counts per experiment and bias.

    Columns: experiment, bias, n_labeled, n_positive, n_negative,
             n_unassessable, pct_labeled
    """
    rows = []
    for exp, group in labeled_df.groupby("experiment"):
        for bias_col in BIAS_LABEL_COLS:
            n_total = len(group)
            n_labeled = int(group[bias_col].notna().sum())
            n_positive = int((group[bias_col] == 1.0).sum())
            n_negative = int((group[bias_col] == 0.0).sum())
            n_unassessable = int(group[bias_col].isna().sum())
            rows.append({
                "experiment": exp,
                "bias": bias_col,
                "n_total": n_total,
                "n_labeled": n_labeled,
                "n_positive": n_positive,
                "n_negative": n_negative,
                "n_unassessable": n_unassessable,
                "pct_labeled": round(100.0 * n_labeled / n_total, 2) if n_total else 0.0,
            })
    return pd.DataFrame(rows)
