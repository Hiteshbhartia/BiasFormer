"""
biasformer.bias_observations
============================
Reusable long-format schema for real-data bias observations: one row per
(participant, experiment, decision unit, bias).  Every row says what
evidence was used, under which experimental condition, by which method,
whether it is assessable, and why not when it is not.

Columns (``OBSERVATION_COLUMNS``)
--------------------------------
participant_id, experiment_id, decision_id   unit of observation (e.g. "learning_phase")
bias                                         registry name
label                                        1 / 0 / NaN (NaN = unassessable, never 0)
intensity                                    0-4 / NaN
evidence                                     the measured quantities behind the label
condition                                    experimental condition / design element used
method                                       operationalization + module
assessable                                   bool
reason                                       why unassessable, or the label rule applied
level                                        "individual" | "population_only" | "unsupported"
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

OBSERVATION_COLUMNS = [
    "participant_id", "experiment_id", "decision_id", "bias", "label", "intensity", "evidence",
    "condition", "method", "assessable", "reason", "level",
]


def make_observation(**kw: Any) -> dict[str, Any]:
    missing = set(OBSERVATION_COLUMNS) - set(kw)
    extra = set(kw) - set(OBSERVATION_COLUMNS)
    if missing or extra:
        raise ValueError(f"observation fields missing={sorted(missing)} extra={sorted(extra)}")
    lab, inten, ok = kw["label"], kw["intensity"], kw["assessable"]
    if ok:
        if lab not in (0.0, 1.0) or not (isinstance(inten, (int, float)) and inten in (0, 1, 2, 3, 4)):
            raise ValueError("assessable observation needs label 0/1 and intensity 0-4")
        if (lab == 1.0) != (inten >= 1):
            raise ValueError("label must be 1 exactly when intensity >= 1")
    else:
        if not (pd.isna(lab) and pd.isna(inten)):
            raise ValueError("unassessable observation must have NaN label and intensity (never 0)")
        if not kw["reason"]:
            raise ValueError("unassessable observation needs a reason")
    return dict(kw)


def confirmation_observations(fits: pd.DataFrame) -> list[dict]:
    rows = []
    for r in fits.itertuples(index=False):
        ok = bool(np.isfinite(getattr(r, "bias_confirmation", np.nan)))
        ev = (f"alpha_con={r.alpha_con:.4f};alpha_dis={r.alpha_dis:.4f};beta={r.beta:.3f};kappa={r.kappa:.3f};"
              f"asymmetry={r.asymmetry:.4f};LR_p={r.lr_p:.3g};n_feedback={r.n_feedback_trials}"
              if hasattr(r, "alpha_con") and np.isfinite(getattr(r, "alpha_con", np.nan))
              else f"n_feedback={r.n_feedback_trials}")
        rows.append(make_observation(
            participant_id=r.participant, experiment_id=r.experiment, decision_id="learning_phase_feedback_trials",
            bias="confirmation", label=float(r.bias_confirmation) if ok else np.nan,
            intensity=float(r.bias_confirmation_intensity) if ok else np.nan, evidence=ev,
            condition="complete feedback (chosen + forgone outcome shown)",
            method="asymmetric RL alpha_CON vs alpha_DIS, MAP, perseveration (biasformer.psych101_confirmation)",
            assessable=ok, reason=r.bias_confirmation_reason, level="individual"))
    return rows


def anchoring_observations(pt: pd.DataFrame, released: bool) -> list[dict]:
    if released:
        # Individual anchoring labels would need their own validated intensity
        # mapping; on the current data the reliability gate is not met.
        raise NotImplementedError("individual anchoring labels are not implemented (reliability gate not met)")
    rows = []
    for r in pt.itertuples(index=False):
        ev = (f"fe_slope_lag1={r.anchoring_slope_lag1:.4f};fe_slope_lag2_placebo={r.anchoring_slope_lag2:.4f};"
              f"n_unrelated_transitions={r.n_unrelated_transitions}")
        rows.append(make_observation(
            participant_id=r.participant, experiment_id=r.experiment, decision_id="all_probability_judgments",
            bias="anchoring", label=np.nan, intensity=np.nan, evidence=ev,
            condition="randomised query order; previous unrelated response as incidental anchor; 3 repetitions per query",
            method="within-query fixed-effects assimilation slope (biasformer.psych101_anchoring)",
            assessable=False,
            reason=("anchoring:unassessable_individually:participant slope split-half reliability below 0.5 - "
                    "exploratory population association; placebo comparison inconclusive"),
            level="population_only"))
    return rows


def framing_observations(experiments: list[str]) -> list[dict]:
    return [make_observation(
        participant_id="*", experiment_id=e, decision_id="*", bias="framing", label=np.nan, intensity=np.nan,
        evidence="see three_bias_analysis.json['framing']",
        condition="no equivalent-outcome gain/loss frame manipulation",
        method="design audit (scripts/build_three_bias_dataset.py)", assessable=False,
        reason="framing:unsupported:no equivalent decisions presented under alternative frames", level="unsupported")
        for e in experiments]


def observations_frame(conf_fits: pd.DataFrame, anchoring_pt: pd.DataFrame, anchoring_released: bool,
                       framing_experiments: list[str]) -> pd.DataFrame:
    rows = (confirmation_observations(conf_fits) + anchoring_observations(anchoring_pt, anchoring_released)
            + framing_observations(framing_experiments))
    return pd.DataFrame(rows, columns=OBSERVATION_COLUMNS)
