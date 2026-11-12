"""
biasformer.psych101_asymmetric_learning
=======================================
REAL-DATA optimism bias (valence-asymmetric reinforcement learning) for
Psych-101 ``lefebvre2017behavioural/exp1.csv`` and ``exp2.csv``
(Lefebvre, Lebreton, Meyniel, Bourgeois-Gironde & Palminteri, 2017,
Nature Human Behaviour 1, 0067).

Design (verified from the transcripts)
--------------------------------------
Four "casinos" (fixed option pairs), 24 visits each, 96 trials.  On each
trial the participant chooses one of two slot machines and sees ONLY the
chosen outcome (partial feedback): {0, 0.5} points in exp1, {−0.5, 0.5} in
exp2.  Reward probabilities are not shown.

Operationalization (the original paper's construct)
---------------------------------------------------
Optimism bias = learning more from positive than from negative prediction
errors (α+ > α−).  Per participant we fit by maximum likelihood:

    δ_t   = r_t − Q(c_t)                 (r rescaled to [−1, 1] or [0, 1])
    Q    ← Q + α+·δ  if δ > 0,  Q + α−·δ  if δ < 0
    P(a)  = σ( β·(Q_a − Q_b) + κ·(prev_a − prev_b) )

κ is a choice-perseveration ("stickiness") term within each casino.  It is
included because omitting perseveration is known to produce spurious α+ > α−
(Katahira 2018, J. Math. Psychol.; Sugawara & Katahira 2021, Sci. Rep.).
Q is initialised at the midpoint of the outcome range (0.5 for exp1, 0 for
exp2, after rescaling).

* asymmetry A = (α+ − α−) / (α+ + α−) ∈ [−1, 1]
* label ``bias_optimism`` = 1 if A > 0, 0 if A ≤ 0 (A < 0 = "pessimistic" /
  negativity-biased learning; recorded but not a separate class)
* UNASSESSABLE when the learning model does not beat a learning-free
  stickiness-only model (likelihood-ratio test, df = 3, p ≥ 0.05): α± are
  then not identifiable, so no label is assigned.
* intensity = optimism_asymmetry_to_intensity(A)  (a-priori cut points
  0 / 0.10 / 0.30 / 0.60, i.e. α+/α− ratios 1, 1.22, 1.86, 4).

Reliability is checked by parameter recovery: see ``parameter_recovery``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

from biasformer.bias_intensity import OPTIMISM_THRESHOLDS, continuous_to_ordinal

EXPERIMENTS = ("lefebvre2017behavioural/exp1.csv", "lefebvre2017behavioural/exp2.csv")
LR_ALPHA = 0.05
BOUNDS = [(0.0, 1.0), (0.0, 1.0), (0.0, 30.0), (-5.0, 5.0)]  # α+, α−, β, κ

_TRIAL = re.compile(
    r"You go to casino (\d+)\. You can choose between machines (\w) and (\w)\. "
    r"You press <<(\w)>> and receive (-?[\d.]+) points\."
)


@dataclass
class Trials:
    casino: np.ndarray   # (T,) int
    chose_first: np.ndarray  # (T,) 1 if chose the first-listed machine of the casino's pair
    reward: np.ndarray   # (T,) rescaled reward
    pair: dict           # casino -> (machineA, machineB) canonical order
    q0: float
    issues: list


def parse_transcript(text: str, experiment: str) -> Trials:
    """Parse a Lefebvre transcript into arrays; machine order per casino is
    canonicalised (sorted letters) so that the listed order on screen does
    not matter."""
    issues: list[str] = []
    cas, first, rew, pairs = [], [], [], {}
    for m in _TRIAL.finditer(text):
        c, a, b, ch, r = int(m.group(1)), m.group(2), m.group(3), m.group(4), float(m.group(5))
        pair = tuple(sorted((a, b)))
        if pairs.setdefault(c, pair) != pair:
            issues.append(f"casino{c}:inconsistent_machines")
        if ch not in pair:
            issues.append(f"casino{c}:choice_not_in_pair")
            continue
        cas.append(c)
        first.append(1 if ch == pair[0] else 0)
        rew.append(r)
    rew = np.asarray(rew, dtype=float)
    if experiment.endswith("exp1.csv"):
        scaled, q0 = rew / 0.5, 0.5          # {0, 0.5} -> {0, 1}
        allowed = {0.0, 1.0}
    else:
        scaled, q0 = rew / 0.5, 0.0          # {-0.5, 0.5} -> {-1, 1}
        allowed = {-1.0, 1.0}
    if len(scaled) and not set(np.round(scaled, 6)) <= allowed:
        issues.append("unexpected_reward_values")
    return Trials(np.asarray(cas, int), np.asarray(first, int), scaled, pairs, q0, issues)


def neg_log_lik(params, tr: Trials, return_probs: bool = False):
    a_pos, a_neg, beta, kappa = params
    q: dict[tuple[int, int], float] = {}
    prev: dict[int, int] = {}
    nll, probs = 0.0, []
    for c, f, r in zip(tr.casino, tr.chose_first, tr.reward):
        qa, qb = q.get((c, 1), tr.q0), q.get((c, 0), tr.q0)
        stick = 0.0
        if c in prev:
            stick = 1.0 if prev[c] == 1 else -1.0
        logit = beta * (qa - qb) + kappa * stick
        p1 = 1.0 / (1.0 + np.exp(-np.clip(logit, -50, 50)))
        p = p1 if f == 1 else 1.0 - p1
        nll -= np.log(max(p, 1e-12))
        probs.append(p1)
        key = (c, f)
        qc = q.get(key, tr.q0)
        d = r - qc
        q[key] = qc + (a_pos if d > 0 else a_neg) * d
        prev[c] = f
    return (nll, np.asarray(probs)) if return_probs else nll


def _null_nll(kappa_arr, tr: Trials) -> float:
    """Learning-free model: stickiness only (β = 0)."""
    return neg_log_lik((0.0, 0.0, 0.0, float(kappa_arr[0])), tr)


def fit_participant(tr: Trials, seed: int = 0, n_starts: int = 12, with_stickiness: bool = True) -> dict[str, Any]:
    """MLE with multiple starts.  ``with_stickiness=False`` fixes κ = 0
    (sensitivity analysis: the model that is known to inflate α+ > α−)."""
    rng = np.random.default_rng(seed)
    bounds = BOUNDS if with_stickiness else BOUNDS[:3] + [(0.0, 0.0)]
    starts = [(0.3, 0.3, 5.0, 0.0), (0.1, 0.5, 3.0, 0.5), (0.5, 0.1, 3.0, 0.5)]
    starts += [tuple(rng.uniform(lo, hi) for lo, hi in BOUNDS) for _ in range(n_starts - len(starts))]
    best = None
    for s in starts:
        s = np.clip(np.asarray(s, dtype=float), [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(neg_log_lik, s, args=(tr,), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    null = minimize(_null_nll, np.array([0.0]), args=(tr,), method="L-BFGS-B", bounds=[bounds[3]])
    lr = 2.0 * (null.fun - best.fun)
    p_lr = float(chi2.sf(max(lr, 0.0), df=3))
    a_pos, a_neg, beta, kappa = (float(x) for x in best.x)
    denom = a_pos + a_neg
    asym = (a_pos - a_neg) / denom if denom > 1e-6 else float("nan")
    return {
        "alpha_pos": a_pos, "alpha_neg": a_neg, "beta": beta, "kappa": kappa,
        "nll": float(best.fun), "nll_null": float(null.fun), "lr_stat": float(lr), "lr_p": p_lr,
        "learning_detected": bool(p_lr < LR_ALPHA), "asymmetry": asym, "n_trials": int(len(tr.reward)),
    }


def optimism_asymmetry_to_intensity(a: float | None) -> float:
    if a is None or not np.isfinite(a):
        return float("nan")
    return continuous_to_ordinal(max(0.0, float(a)), OPTIMISM_THRESHOLDS)


def label_participants(sessions: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """sessions: experiment, participant, text → one labeled row per participant."""
    rows = []
    for i, r in enumerate(sessions.itertuples(index=False)):
        tr = parse_transcript(r.text, r.experiment)
        rec: dict[str, Any] = {"experiment": r.experiment, "participant": str(r.participant),
                               "parse_issues": ";".join(tr.issues)}
        if tr.issues or len(tr.reward) < 40:
            rec.update({"learning_detected": False, "asymmetry": np.nan,
                        "bias_optimism": np.nan, "bias_optimism_intensity": np.nan,
                        "bias_optimism_reason": "optimism:unassessable:parse_issue_or_too_few_trials"})
            rows.append(rec)
            continue
        fit = fit_participant(tr, seed=seed + i)
        rec.update(fit)
        if not fit["learning_detected"] or not np.isfinite(fit["asymmetry"]):
            rec.update({"bias_optimism": np.nan, "bias_optimism_intensity": np.nan,
                        "bias_optimism_reason": f"optimism:unassessable:no_learning_signal(LR p={fit['lr_p']:.3f})"})
        else:
            a = fit["asymmetry"]
            rec.update({"bias_optimism": float(a > 0), "bias_optimism_intensity": optimism_asymmetry_to_intensity(a),
                        "bias_optimism_reason": (f"optimism:asymmetry={a:.4f}(alpha+={fit['alpha_pos']:.3f},"
                                                 f"alpha-={fit['alpha_neg']:.3f},kappa={fit['kappa']:.3f},LR p={fit['lr_p']:.2g})")})
        rows.append(rec)
    return pd.DataFrame(rows)


def simulate(params, tr: Trials, p_reward: dict, rng: np.random.Generator) -> Trials:
    """Simulate choices on the participant's own casino sequence with given
    parameters and per-machine reward probabilities."""
    a_pos, a_neg, beta, kappa = params
    lo, hi = (0.0, 1.0) if tr.q0 == 0.5 else (-1.0, 1.0)
    q, prev, first, rew = {}, {}, [], []
    for c in tr.casino:
        qa, qb = q.get((c, 1), tr.q0), q.get((c, 0), tr.q0)
        stick = (1.0 if prev[c] == 1 else -1.0) if c in prev else 0.0
        p1 = 1.0 / (1.0 + np.exp(-np.clip(beta * (qa - qb) + kappa * stick, -50, 50)))
        f = int(rng.random() < p1)
        r = hi if rng.random() < p_reward[(c, f)] else lo
        qc = q.get((c, f), tr.q0)
        d = r - qc
        q[(c, f)] = qc + (a_pos if d > 0 else a_neg) * d
        prev[c] = f
        first.append(f)
        rew.append(r)
    return Trials(tr.casino.copy(), np.asarray(first), np.asarray(rew), tr.pair, tr.q0, [])


def empirical_reward_probs(tr: Trials) -> dict:
    """Per-machine win frequency observed by THIS participant, with a
    Beta(1,1) prior for rarely sampled machines.  Used only to simulate."""
    hi = 1.0
    out = {}
    for c in np.unique(tr.casino):
        for f in (0, 1):
            m = (tr.casino == c) & (tr.chose_first == f)
            wins = float((tr.reward[m] == hi).sum())
            out[(int(c), f)] = (wins + 1.0) / (m.sum() + 2.0)
    return out


def parameter_recovery(labeled: pd.DataFrame, sessions: pd.DataFrame, seed: int = 123) -> dict[str, Any]:
    """Simulate each assessable participant with their fitted parameters,
    refit, and compare asymmetry / label."""
    rng = np.random.default_rng(seed)
    texts = {(r.experiment, str(r.participant)): r.text for r in sessions.itertuples(index=False)}
    true_a, rec_a, true_l, rec_l, rec_assess = [], [], [], [], []
    for i, r in enumerate(labeled[labeled["bias_optimism"].notna()].itertuples(index=False)):
        tr = parse_transcript(texts[(r.experiment, r.participant)], r.experiment)
        sim = simulate((r.alpha_pos, r.alpha_neg, r.beta, r.kappa), tr, empirical_reward_probs(tr), rng)
        fit = fit_participant(sim, seed=seed + i)
        true_a.append(r.asymmetry)
        true_l.append(r.bias_optimism)
        rec_assess.append(fit["learning_detected"])
        rec_a.append(fit["asymmetry"])
        rec_l.append(float(fit["asymmetry"] > 0) if np.isfinite(fit["asymmetry"]) else np.nan)
    ta, ra = np.asarray(true_a), np.asarray(rec_a)
    ok = np.isfinite(ra)
    from scipy.stats import spearmanr
    return {
        "n_simulated": int(len(ta)),
        "n_recovered_learning_detected": int(np.sum(rec_assess)),
        "asymmetry_pearson_r": float(np.corrcoef(ta[ok], ra[ok])[0, 1]) if ok.sum() > 2 else None,
        "asymmetry_spearman_r": float(spearmanr(ta[ok], ra[ok]).statistic) if ok.sum() > 2 else None,
        "label_agreement": float(np.mean(np.asarray(true_l)[ok] == np.asarray(rec_l)[ok])) if ok.any() else None,
        "intensity_exact_agreement": float(np.mean(
            [optimism_asymmetry_to_intensity(a) == optimism_asymmetry_to_intensity(b)
             for a, b in zip(ta[ok], ra[ok])])) if ok.any() else None,
    }
