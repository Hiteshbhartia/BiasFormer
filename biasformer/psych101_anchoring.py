"""
biasformer.psych101_anchoring
=============================
Incidental anchoring by preceding judgments in Psych-101
``zhu2020bayesian/exp1.csv`` and ``exp2.csv`` (Zhu, Sanborn & Chater, 2020).

Why this is the only anchoring design in Psych-101
--------------------------------------------------
No Psych-101 experiment presents an experimenter-chosen anchor (e.g.
"higher or lower than 65?") with an anchor-free or low/high-anchor control.
zhu2020bayesian, however, contains a natural experiment:

* every participant answers the SAME probability query three times, so each
  person provides their own baseline for each query, and
* the query ORDER is randomised per participant (26/55 and 43/73 distinct
  opening sequences), so the response given immediately before a query is an
  incidental number that varies randomly across the three repetitions.

If judgments assimilate toward the previous (unrelated) response - an
incidental, self-generated anchor (Epley & Gilovich 2001; Critcher &
Gilovich 2008) - the repetition of a query that follows a high response
should be higher than the repetitions of the same query that follow lower
responses.

Operationalization
------------------
Within-query fixed-effects regression (all responses in percentage points):

    y_t − ȳ_q  =  b · (a_t − ā_q)  +  c · (pos_t − pos̄_q)  +  e

y_t is the estimate for query q at position t, and a_t is the response at
t−1 (the anchor).  The bars are means over that participant's repetitions
of q.  pos is the position in the session (drift control).

* Only transitions where the previous query concerns a DIFFERENT event pair
  (no shared weather term) are used, so logical relations between
  consecutive queries cannot produce the correlation.
* b = average fraction of the distance to the anchor that the estimate
  moves, the same quantity as the classic anchoring index
  |D_anchor − D_neutral| / |A − D_neutral| (``ANCHORING_THRESHOLDS``).
* Placebo: the same regression with the response at t−2.  A causal lag-1
  anchor predicts b(lag1) > b(lag2), whereas slow drift and general
  response-style autocorrelation affect both lags.

Individual labels are only released if the participant-level slope is
reliable (split-half Spearman-Brown ≥ 0.5); otherwise anchoring is reported
as an exploratory population association only. The current lag-1 minus lag-2
placebo comparison is inconclusive; this is not statistically established
incidental anchoring.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

EXPERIMENTS = ("zhu2020bayesian/exp1.csv", "zhu2020bayesian/exp2.csv")
MIN_RELIABILITY = 0.5

_QUERY = re.compile(
    r"(?:What is the probability that the weather will be (.*?) on a random day in England\?|"
    r"If the weather in England is (.*?) on a random day, what is the probability that the weather will also be "
    r"(.*?) on the same day\?) You estimate <<(.*?)>>%"
)
_NEG = re.compile(r"\bnot\b|\band\b|\bor\b")


def _terms(q: str) -> frozenset:
    """Weather terms of a query (negation/connectives removed)."""
    words = re.split(r"[|\s]+", _NEG.sub(" ", q))
    return frozenset(w for w in words if w)


def parse_sequence(text: str) -> list[dict[str, Any]]:
    seq = []
    for marg, cond, cons, raw in _QUERY.findall(text):
        q = marg if marg else f"{cond}|{cons}"
        try:
            v = float(raw)
        except ValueError:
            continue
        seq.append({"query": q, "value": v, "terms": _terms(q)})
    return seq


def transitions(seq: list[dict], lag: int = 1, unrelated_only: bool = True) -> list[tuple]:
    n = len(seq)
    out = []
    for t in range(lag, n):
        cur, prev = seq[t], seq[t - lag]
        if unrelated_only and (cur["terms"] & prev["terms"]):
            continue
        out.append((cur["query"], cur["value"], prev["value"], t / n))
    return out


def fe_slope(rows: list[tuple]) -> tuple[float, int]:
    """Within-query FE slope of response on anchor, controlling position."""
    groups: dict = defaultdict(list)
    for q, y, a, pos in rows:
        groups[q].append((y, a, pos))
    ys, xs, ps = [], [], []
    for v in groups.values():
        if len(v) < 2:
            continue
        m = np.asarray(v, dtype=float)
        m = m - m.mean(axis=0)
        ys.extend(m[:, 0])
        xs.extend(m[:, 1])
        ps.extend(m[:, 2])
    if len(ys) < 5 or np.var(xs) == 0:
        return float("nan"), len(ys)
    X = np.column_stack([xs, ps])
    b = np.linalg.lstsq(X, np.asarray(ys), rcond=None)[0]
    return float(b[0]), len(ys)


def participant_table(sessions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in sessions.itertuples(index=False):
        seq = parse_sequence(r.text)
        t1 = transitions(seq, 1)
        b1, n1 = fe_slope(t1)
        b2, _ = fe_slope(transitions(seq, 2))
        bo, _ = fe_slope(t1[0::2])
        be, _ = fe_slope(t1[1::2])
        rows.append({"experiment": r.experiment, "participant": str(r.participant), "n_responses": len(seq),
                     "n_unrelated_transitions": n1, "anchoring_slope_lag1": b1, "anchoring_slope_lag2": b2,
                     "slope_half_odd": bo, "slope_half_even": be, "_seq": seq})
    return pd.DataFrame(rows)


def _pooled(seqs: list[list[dict]], lag: int) -> tuple[float, int]:
    rows = []
    for i, seq in enumerate(seqs):
        rows.extend((f"{i}::{q}", y, a, pos) for q, y, a, pos in transitions(seq, lag))
    return fe_slope(rows)


def population_effect(ptab: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Pooled FE slopes (participant × query fixed effects) with a
    participant-level bootstrap for lag 1, lag 2 and their difference."""
    seqs = list(ptab["_seq"])
    b1, n1 = _pooled(seqs, 1)
    b2, n2 = _pooled(seqs, 2)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(seqs), len(seqs))
        s = [seqs[i] for i in idx]
        boots.append((_pooled(s, 1)[0], _pooled(s, 2)[0]))
    bt = np.asarray(boots)
    diff = bt[:, 0] - bt[:, 1]

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    return {
        "lag1_slope": b1, "lag1_n": n1, "lag1_ci95": ci(bt[:, 0]),
        "lag2_placebo_slope": b2, "lag2_n": n2, "lag2_ci95": ci(bt[:, 1]),
        "lag1_minus_lag2": b1 - b2, "lag1_minus_lag2_ci95": ci(diff),
        "bootstrap_p_lag1_le_lag2": float(np.mean(diff <= 0)),
        "bootstrap": f"{n_boot} participant-level resamples",
        "scale": "fraction of the distance to the previous response (0 = none, 1 = full assimilation)",
    }


def reliability(ptab: pd.DataFrame) -> dict[str, Any]:
    d = ptab[["slope_half_odd", "slope_half_even"]].dropna()
    if len(d) < 5:
        return {"n": int(len(d)), "split_half_r": None, "spearman_brown": None}
    r = float(np.corrcoef(d["slope_half_odd"], d["slope_half_even"])[0, 1])
    sb = 2 * r / (1 + r) if r > -1 else float("nan")
    return {"n": int(len(d)), "split_half_r": r, "spearman_brown": float(sb),
            "individual_labels_released": bool(np.isfinite(sb) and sb >= MIN_RELIABILITY),
            "release_threshold": MIN_RELIABILITY}
