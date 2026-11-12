"""
biasformer.confirmation_features
================================
NON-LEAKY model inputs for real-data confirmation-bias prediction.

The confirmation label (``psych101_confirmation``) is fitted ONLY on
complete-feedback learning trials.  The features below use ONLY other
behaviour of the same participant, so the label is never a function of the
inputs:

garcia2023experiential (label from part 1)  →  features from parts 2 + 3
    part 2: choices between a learned option and a described lottery
            ("You can choose between option N and the following option by
            pressing button P: -1.0 point with 60.0% chance and 1.0 point
            with 40.0% chance.")
    part 3: stated odds that each learned option pays 1 point
plonsky2018when / CPC18 (label from feedback trials)  →  features from the
    no-feedback trials (first 5 encounters of each problem), using only the
    problem DESCRIPTIONS and choices.

``assert_segment_free_of_label_trials`` is called on every extracted
segment and raises if any label-defining (feedback) trial is present.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from biasformer.psych101_confirmation import CPC18, GARCIA, _CPC_OPT, _CPC_TRIAL, _G

_P2 = re.compile(
    r"You can choose between option (\w) and the following option by pressing button (\w): "
    r"(-?[\d.]+) points? with ([\d.]+)% chance and (-?[\d.]+) points? with ([\d.]+)% chance\. You press <<(\w)>>"
)
_P3 = re.compile(r"Q: What are the odds that option (\w) gives 1\.0 points\? A: <<(-?[\d.]+)>>%")
_OUTCOME = re.compile(r"(-?[\d.]+) points with (unknown|[\d.]+%)")
_FEEDBACK = re.compile(r"You would have (?:gotten|gained|lost)")

GARCIA_FEATURES = ["g_p2_n", "g_p2_learned_choice_rate", "g_p2_pwin_sensitivity", "g_p3_n", "g_p3_mean",
                   "g_p3_sd", "g_p3_min", "g_p3_max", "g_p3_extremeness", "g_p3_share_50", "g_consistency"]
CPC_FEATURES = ["c_nf_n", "c_nf_higher_ev", "c_nf_higher_var", "c_nf_ambiguous", "c_nf_switch", "c_nf_higher_max"]
FAMILY_FEATURES = ["fam_garcia", "fam_cpc18"]
FEATURE_NAMES = GARCIA_FEATURES + CPC_FEATURES + FAMILY_FEATURES


def assert_segment_free_of_label_trials(segment: str) -> None:
    if _G.search(segment) or _FEEDBACK.search(segment):
        raise AssertionError("leakage: feature segment contains complete-feedback (label-defining) trials")


def garcia_segment(text: str) -> str:
    """Everything after the last part-1 learning trial (parts 2 and 3)."""
    last = None
    for m in _G.finditer(text):
        last = m
    seg = text[last.end():] if last else text
    assert_segment_free_of_label_trials(seg)
    return seg


def garcia_features(text: str) -> dict[str, float]:
    seg = garcia_segment(text)
    p2 = _P2.findall(seg)
    chose_learned, pwin, per_opt = [], [], {}
    for learned, button, v1, p1, v2, p2_, ch in p2:
        pw = float(p2_) / 100.0 if float(v2) > float(v1) else float(p1) / 100.0
        c = 1.0 if ch == learned else 0.0
        chose_learned.append(c)
        pwin.append(pw)
        per_opt.setdefault(learned, []).append(c)
    est = {o: float(v) for o, v in _P3.findall(seg)}
    f = {k: np.nan for k in GARCIA_FEATURES}
    f["g_p2_n"] = float(len(p2))
    if chose_learned:
        f["g_p2_learned_choice_rate"] = float(np.mean(chose_learned))
        x, y = np.asarray(pwin), 1.0 - np.asarray(chose_learned)   # y = chose the lottery
        f["g_p2_pwin_sensitivity"] = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 0.0
    vals = np.asarray(list(est.values()))
    f["g_p3_n"] = float(len(vals))
    if len(vals):
        f.update({"g_p3_mean": vals.mean() / 100, "g_p3_sd": vals.std() / 100, "g_p3_min": vals.min() / 100,
                  "g_p3_max": vals.max() / 100, "g_p3_extremeness": np.abs(vals - 50).mean() / 50,
                  "g_p3_share_50": float(np.mean(vals == 50))})
    common = [o for o in per_opt if o in est]
    if len(common) >= 3:
        a = np.asarray([np.mean(per_opt[o]) for o in common])
        b = np.asarray([est[o] for o in common])
        f["g_consistency"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    return f


def _moments(desc: str) -> tuple[float, float, float, bool]:
    outs = _OUTCOME.findall(desc)
    v = np.asarray([float(a) for a, _ in outs])
    amb = any(p == "unknown" for _, p in outs)
    p = np.full(len(v), 1.0 / len(v)) if amb else np.asarray([float(p.rstrip("%")) / 100 for _, p in outs])
    ev = float(v @ p)
    return ev, float(((v - ev) ** 2) @ p), float(v.max()), amb


def cpc18_features(text: str) -> dict[str, float]:
    n = hev = hvar = sw = hmax = 0
    amb_n = amb_c = 0
    nvar = nmax = 0
    for blk in re.split(r"\n\n(?=Option \w delivers)", text):
        opts = _CPC_OPT.findall(blk + "\n")
        if len(opts) != 2:
            continue
        (la, da), (lb, db) = opts
        ma, mb = _moments(da), _moments(db)
        body = blk.split("\n", 2)[-1]
        prev = None
        for ch, gl, *_ in _CPC_TRIAL.findall(body):
            if gl:          # feedback trial = label-defining → skip
                continue
            mine, other = (ma, mb) if ch == la else (mb, ma)
            n += 1
            hev += mine[0] > other[0]
            if mine[1] != other[1]:
                nvar += 1
                hvar += mine[1] > other[1]
            if mine[2] != other[2]:
                nmax += 1
                hmax += mine[2] > other[2]
            if ma[3] != mb[3]:
                amb_n += 1
                amb_c += mine[3]
            if prev is not None:
                sw += ch != prev
            prev = ch
    f = {k: np.nan for k in CPC_FEATURES}
    f["c_nf_n"] = float(n)
    if n:
        f["c_nf_higher_ev"] = hev / n
        f["c_nf_switch"] = sw / max(n - 1, 1)
        f["c_nf_higher_var"] = hvar / nvar if nvar else np.nan
        f["c_nf_higher_max"] = hmax / nmax if nmax else np.nan
        f["c_nf_ambiguous"] = amb_c / amb_n if amb_n else np.nan
    return f


def features_for(experiment: str, text: str) -> dict[str, float]:
    f = {k: np.nan for k in FEATURE_NAMES}
    if experiment in GARCIA:
        f.update(garcia_features(text))
        f["fam_garcia"], f["fam_cpc18"] = 1.0, 0.0
    elif experiment == CPC18:
        f.update(cpc18_features(text))
        f["fam_garcia"], f["fam_cpc18"] = 0.0, 1.0
    else:
        raise ValueError(experiment)
    return f


def to_matrix(rows: list[dict[str, Any]], train_means: dict[str, float] | None = None
              ) -> tuple[np.ndarray, dict[str, float]]:
    """Feature matrix with NaN imputed by TRAIN means (computed here when
    ``train_means`` is None) plus missingness indicators; standardisation is
    left to the caller (fit on train only)."""
    X = np.asarray([[r[k] for k in FEATURE_NAMES] for r in rows], dtype=float)
    if train_means is None:
        train_means = {k: float(np.nanmean(X[:, j])) if np.isfinite(X[:, j]).any() else 0.0
                       for j, k in enumerate(FEATURE_NAMES)}
    miss = np.isnan(X).astype(float)
    for j, k in enumerate(FEATURE_NAMES):
        X[np.isnan(X[:, j]), j] = train_means[k]
    return np.hstack([X, miss]), train_means
