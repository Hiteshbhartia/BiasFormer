"""
biasformer.psych101_conjunction
===============================
REAL-DATA conjunction/disjunction fallacy (violations of the extension rule
of probability) for Psych-101 ``zhu2020bayesian/exp1.csv`` and ``exp2.csv``
(Zhu, Sanborn & Chater, 2020, Psychological Review 127, 719-748).

Design (verified from the transcripts)
--------------------------------------
Each participant estimates (0-100 %) the probability of weather events for
two (exp1) or three (exp2) event pairs A/B, e.g. "icy"/"frosty": the
marginals A, B, not A, not B, conjunctions ("A and not B", ...),
disjunctions ("not A or B", ...) and conditionals.  Every query is asked
THREE times (40 or 60 distinct queries × 3 = 120 or 180 responses).
There is no correct answer for any single judgment, but the extension rule
must hold for any coherent set of judgments:

    P(X and Y) ≤ min(P(X), P(Y))         P(X or Y) ≥ max(P(X), P(Y))

Operationalization
------------------
For every conjunction/disjunction query whose two component events were
also judged by the same participant, the *excess* is

    conjunction:  P̂(X∧Y) − min(P̂(X), P̂(Y))
    disjunction:  max(P̂(X), P̂(Y)) − P̂(X∨Y)

(probability units, positive = violation), where P̂ is the mean of the three
repetitions of that query.  Participant measurement = mean excess over all
tests (16 in exp1, 24 in exp2).

* label ``bias_conjunction_fallacy`` = 1 if mean excess > 0 (the
  participant's judgments violate the extension rule *on average*), else 0.
  A single violation is NOT enough: independent response noise alone makes
  isolated violations common (Costello & Watts 2014; Zhu et al. 2020).
* intensity = conjunction_excess_to_intensity(mean excess); a-priori cut
  points 0 / 0.05 / 0.10 / 0.20 (5, 10, 20 percentage points).
* UNASSESSABLE when fewer than 8 complete tests are available or any
  estimate is outside 0-100.

Interpretation: this measures the conjunction/disjunction fallacy, the
canonical behavioural signature studied under the *representativeness
heuristic*.  With weather events (no narrative descriptions) the mechanism
is not established - Zhu et al. explain it with noisy sampling - so the
label is named after the behaviour, not the heuristic.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from biasformer.bias_intensity import CONJUNCTION_THRESHOLDS, continuous_to_ordinal

EXPERIMENTS = ("zhu2020bayesian/exp1.csv", "zhu2020bayesian/exp2.csv")
MIN_TESTS = 8

_MARGINAL = re.compile(
    r"What is the probability that the weather will be (.*?) on a random day in England\? You estimate <<(.*?)>>%"
)


def conjunction_excess_to_intensity(excess: float | None) -> float:
    if excess is None or not np.isfinite(excess):
        return float("nan")
    return continuous_to_ordinal(max(0.0, float(excess)), CONJUNCTION_THRESHOLDS)


def parse_estimates(text: str) -> tuple[dict[str, list[float]], list[str]]:
    """Unconditional queries → {event string: [estimates in % per repetition]}."""
    est: dict[str, list[float]] = defaultdict(list)
    issues: list[str] = []
    for event, raw in _MARGINAL.findall(text):
        try:
            v = float(raw)
        except ValueError:
            issues.append(f"non_numeric:{event}")
            continue
        if not 0.0 <= v <= 100.0:
            issues.append(f"out_of_range:{event}")
            continue
        est[event.strip()].append(v)
    return dict(est), issues


def extension_tests(est: dict[str, float]) -> list[dict[str, Any]]:
    """All conjunction/disjunction tests whose components were judged."""
    out = []
    for event, v in est.items():
        for op, kind in ((" and ", "conjunction"), (" or ", "disjunction")):
            if op not in event:
                continue
            x, y = (s.strip() for s in event.split(op, 1))
            if x not in est or y not in est:
                continue
            bound = min(est[x], est[y]) if kind == "conjunction" else max(est[x], est[y])
            excess = (v - bound) if kind == "conjunction" else (bound - v)
            out.append({"query": event, "kind": kind, "estimate": v, "bound": bound, "excess": excess / 100.0})
    return out


def measure_participant(text: str) -> dict[str, Any]:
    reps, issues = parse_estimates(text)
    mean_est = {k: float(np.mean(v)) for k, v in reps.items()}
    tests = extension_tests(mean_est)
    n_rep = min((len(v) for v in reps.values()), default=0)
    per_rep = []
    for i in range(n_rep):
        t = extension_tests({k: v[i] for k, v in reps.items()})
        per_rep.append(float(np.mean([x["excess"] for x in t])) if t else np.nan)
    rec: dict[str, Any] = {
        "n_tests": len(tests),
        "n_conjunction_tests": sum(t["kind"] == "conjunction" for t in tests),
        "n_disjunction_tests": sum(t["kind"] == "disjunction" for t in tests),
        "n_repetitions": n_rep,
        "parse_issues": ";".join(issues),
        "violation_rate": float(np.mean([t["excess"] > 0 for t in tests])) if tests else np.nan,
        "mean_conjunction_excess": float(np.mean([t["excess"] for t in tests if t["kind"] == "conjunction"]))
        if any(t["kind"] == "conjunction" for t in tests) else np.nan,
        "mean_disjunction_excess": float(np.mean([t["excess"] for t in tests if t["kind"] == "disjunction"]))
        if any(t["kind"] == "disjunction" for t in tests) else np.nan,
        "extension_excess_raw": float(np.mean([t["excess"] for t in tests])) if tests else np.nan,
    }
    for i, v in enumerate(per_rep[:3]):
        rec[f"extension_excess_rep{i + 1}"] = v
    return rec


def label_participants(sessions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in sessions.itertuples(index=False):
        rec = {"experiment": r.experiment, "participant": str(r.participant), **measure_participant(r.text)}
        e = rec["extension_excess_raw"]
        if rec["parse_issues"] or rec["n_tests"] < MIN_TESTS or not np.isfinite(e):
            rec["bias_conjunction_fallacy"] = np.nan
            rec["bias_conjunction_fallacy_intensity"] = np.nan
            rec["bias_conjunction_fallacy_reason"] = (
                f"conjunction_fallacy:unassessable:n_tests={rec['n_tests']}<{MIN_TESTS}_or_invalid_estimates")
        else:
            rec["bias_conjunction_fallacy"] = float(e > 0)
            rec["bias_conjunction_fallacy_intensity"] = conjunction_excess_to_intensity(e)
            rec["bias_conjunction_fallacy_reason"] = (
                f"conjunction_fallacy:mean_extension_excess={e:.4f}"
                f"(n_tests={rec['n_tests']},violation_rate={rec['violation_rate']:.3f},3-rep means)")
        rows.append(rec)
    return pd.DataFrame(rows)


def repetition_reliability(df: pd.DataFrame) -> dict[str, Any]:
    """Mean inter-repetition correlation of the participant measurement and
    Spearman-Brown reliability of the 3-repetition mean."""
    cols = [c for c in ("extension_excess_rep1", "extension_excess_rep2", "extension_excess_rep3") if c in df]
    m = df[cols].dropna().to_numpy()
    if m.shape[0] < 5 or m.shape[1] < 2:
        return {"n": int(m.shape[0]), "mean_inter_rep_r": None, "spearman_brown": None}
    c = np.corrcoef(m.T)
    k = m.shape[1]
    r = float(np.mean(c[np.triu_indices(k, 1)]))
    return {"n": int(m.shape[0]), "mean_inter_rep_r": r, "spearman_brown": float(k * r / (1 + (k - 1) * r))}
