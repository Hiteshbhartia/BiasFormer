"""
biasformer.psych101_recency
===========================
Recency effect in decisions from experience - Psych-101
``wulff2018sampling/exp1.csv`` (Wulff, Mergenthaler-Canseco & Hertwig, 2018,
Psychological Bulletin 144, 140-176; meta-analytic data set).

STATUS: population-level effect only.  Participant-level labels are NOT
released as model targets, because their reliability is too low (see
``split_half_reliability``; measured Spearman-Brown 0.10-0.33).

Design (verified)
-----------------
Each problem: the participant freely samples outcomes from two lotteries
("You press <<K>> and observe 4.0 points."), stops, and makes one
consequential choice.  37,357 problems from 3,942 participants.

Operationalization (Hertwig, Barron, Weber & Erev, 2004)
--------------------------------------------------------
For each option, split its own samples into first and second half and
compare the options' means within each half.  A problem is DISCORDANT
when the first halves favour one option and the second halves the other.
In a discordant problem the final choice either follows the late samples
(recency-consistent) or the early samples (primacy-consistent).

* population effect: P(follow late) over all discordant problems vs 0.5
* participant index: fraction of that participant's discordant problems in
  which the choice followed the late samples

Confounders: optional stopping (participants decide when to stop, so the
late samples are endogenous), unequal sample sizes between options, and
ties.  The measure says that late samples predict choice better than early
ones; it does not isolate a memory mechanism.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

EXPERIMENT = "wulff2018sampling/exp1.csv"

_SAMPLE = re.compile(r"You press <<(\w)>> and observe (-?[\d.]+) points\.")
_FINAL = re.compile(
    r"(?:You press <<\w>> to stop sampling and then press|You are asked to choose one lottery for real and you press) <<(\w)>>"
)


def classify_problem(block: str) -> dict[str, Any]:
    """Return {'status': 'discordant'|'concordant'|'unusable', 'follow_late': 0/1/None}."""
    finals = _FINAL.findall(block)
    if len(finals) != 1:
        return {"status": "unusable", "reason": "no_unique_final_choice", "follow_late": None}
    samples: dict[str, list[float]] = defaultdict(list)
    for k, v in _SAMPLE.findall(block):
        samples[k].append(float(v))
    if len(samples) != 2 or any(len(v) < 2 for v in samples.values()):
        return {"status": "unusable", "reason": "fewer_than_2_samples_per_option", "follow_late": None}
    (a, va), (b, vb) = samples.items()
    ea, la = np.mean(va[: len(va) // 2]), np.mean(va[len(va) // 2:])
    eb, lb = np.mean(vb[: len(vb) // 2]), np.mean(vb[len(vb) // 2:])
    if ea == eb or la == lb:
        return {"status": "unusable", "reason": "tie_within_a_half", "follow_late": None}
    early_fav = a if ea > eb else b
    late_fav = a if la > lb else b
    if early_fav == late_fav:
        return {"status": "concordant", "reason": "halves_agree", "follow_late": None}
    choice = finals[0]
    if choice not in samples:
        return {"status": "unusable", "reason": "choice_not_sampled_option", "follow_late": None}
    return {"status": "discordant", "reason": "", "follow_late": int(choice == late_fav)}


def participant_sequences(sessions: pd.DataFrame) -> pd.DataFrame:
    """One row per participant: list of discordant outcomes (1 = followed late)."""
    rows = []
    for r in sessions.itertuples(index=False):
        blocks = r.text.split("You encounter a new choice problem:")[1:]
        res = [classify_problem(b) for b in blocks]
        seq = [x["follow_late"] for x in res if x["status"] == "discordant"]
        rows.append({
            "experiment": r.experiment, "participant": str(r.participant),
            "n_problems": len(blocks),
            "n_discordant": len(seq),
            "n_unusable": sum(x["status"] == "unusable" for x in res),
            "recency_index": float(np.mean(seq)) if seq else np.nan,
            "discordant_sequence": seq,
        })
    return pd.DataFrame(rows)


def population_effect(pdf: pd.DataFrame) -> dict[str, Any]:
    from scipy.stats import binomtest

    allc = [x for s in pdf["discordant_sequence"] for x in s]
    k, n = int(sum(allc)), len(allc)
    test = binomtest(k, n, 0.5) if n else None
    ci = test.proportion_ci(confidence_level=0.95) if test else None
    return {
        "n_discordant_problems": n,
        "n_follow_late": k,
        "p_follow_late": k / n if n else None,
        "binomial_p_two_sided": float(test.pvalue) if test else None,
        "ci95": [float(ci.low), float(ci.high)] if ci else None,
        "n_participants_with_discordant": int((pdf["n_discordant"] > 0).sum()),
        "note": "Problems pooled across participants; not adjusted for clustering within participants.",
    }


def split_half_reliability(pdf: pd.DataFrame, min_discordant: int) -> dict[str, Any]:
    odd, even = [], []
    for s in pdf["discordant_sequence"]:
        if len(s) >= min_discordant:
            odd.append(np.mean(s[0::2]))
            even.append(np.mean(s[1::2]))
    if len(odd) < 5 or np.std(odd) == 0 or np.std(even) == 0:
        # too few participants, or no between-participant variance → r undefined
        return {"min_discordant": min_discordant, "n": len(odd), "split_half_r": None, "spearman_brown": None}
    r = float(np.corrcoef(odd, even)[0, 1])
    return {"min_discordant": min_discordant, "n": len(odd), "split_half_r": r,
            "spearman_brown": float(2 * r / (1 + r))}
