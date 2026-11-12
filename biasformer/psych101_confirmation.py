"""
biasformer.psych101_confirmation
================================
REAL-DATA confirmation bias in reinforcement learning with COMPLETE
feedback (Palminteri, Lefebvre, Kilford & Blakemore, 2017, PLoS Comput.
Biol. 13:e1005684; Lefebvre et al. 2022, Trends Neurosci.).

Construct
---------
When both the chosen and the forgone outcome are shown, information can
CONFIRM the choice (chosen outcome better than expected, or forgone outcome
worse than expected) or DISCONFIRM it (chosen worse, forgone better).
Confirmation bias = learning more from confirmatory than from
disconfirmatory information: α_CON > α_DIS.  This is differential
treatment of supporting vs contradicting evidence, with the participant's
own choice as the hypothesis - not mere persistence (perseveration is
modelled separately by κ).

Model (per participant, maximum likelihood)
-------------------------------------------
    δ_c = r_c − Q_c ;  Q_c += (α_CON if δ_c > 0 else α_DIS) · δ_c
    δ_u = r_u − Q_u ;  Q_u += (α_DIS if δ_u > 0 else α_CON) · δ_u
    P(a) = σ( β·(Q_a − Q_b) + κ·stick )        (stick = ±1, previous choice in the same problem)

Estimates are MAP with weakly informative priors (α ~ Beta(1.1,1.1),
β ~ Gamma(1.2, scale 5), κ ~ N(0,1)), which prevents degenerate boundary
solutions (e.g. α_CON = 0.01, α_DIS = 0 → A = 1).  Rewards are rescaled per problem to [−1, 1] (garcia: ±1 already; CPC18:
by the problem's outcome range).  Q starts at 0 (garcia: midpoint) or at
the DESCRIBED expected value of each option (CPC18), so learning is
measured relative to what the description already conveys.

Label / intensity / assessability
---------------------------------
* A = (α_CON − α_DIS)/(α_CON + α_DIS); label ``bias_confirmation`` = 1 if A > 0.
* UNASSESSABLE if the learning model does not beat the same model without
  learning (α_CON = α_DIS = 0; β, κ free) - likelihood-ratio test, df = 2,
  p ≥ .05 - or if parsing fails / < 40 feedback trials.
* intensity from A with a-priori cut points 0 / 0.10 / 0.30 / 0.60
  (α_CON/α_DIS ratios 1, 1.22, 1.86, 4) - the same ratio scale as optimism.

Supported experiments: garcia2023experiential exp1-4 (learning phase =
part 1) and plonsky2018when (CPC18, trials with feedback).  choices13k
(peterson2021using) was examined and rejected (≤ 5 trials per problem;
see three_bias_feasibility_matrix.csv).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist
from scipy.stats import chi2, gamma, norm

from biasformer.bias_intensity import CONFIRMATION_LEARNING_THRESHOLDS, continuous_to_ordinal

GARCIA = tuple(f"garcia2023experiential/exp{i}.csv" for i in (1, 2, 3, 4))
CPC18 = "plonsky2018when/exp1.csv"
EXPERIMENTS = GARCIA + (CPC18,)
LR_ALPHA = 0.05
MIN_FEEDBACK_TRIALS = 40
BOUNDS = [(0.0, 1.0), (0.0, 1.0), (0.0, 30.0), (-5.0, 5.0)]  # α_CON, α_DIS, β, κ


@dataclass
class FeedbackTrials:
    problem: list            # problem id per trial
    chose_first: np.ndarray  # 1 if the canonical first option was chosen
    r_first: np.ndarray      # rescaled outcome of first option (NaN = no feedback)
    r_second: np.ndarray
    q0: dict                 # problem -> (Q0_first, Q0_second)
    issues: list = field(default_factory=list)

    @property
    def n_feedback(self) -> int:
        return int(np.sum(~np.isnan(self.r_first)))


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

_G = re.compile(
    r"You can choose between option (\w) and option (\w)\. You press <<(\w)>> and get (-?[\d.]+) points\. "
    r"You would have gotten (-?[\d.]+) points had you chosen option (\w) instead\."
)


def parse_garcia(text: str) -> FeedbackTrials:
    """Part 1 (learning phase) only: complete feedback, outcomes ±1."""
    prob, first, r1, r2, q0, issues = [], [], [], [], {}, []
    for a, b, ch, rc, ru, other in _G.findall(text):
        pair = tuple(sorted((a, b)))
        if ch not in pair or other not in pair or other == ch:
            issues.append("inconsistent_trial")
            continue
        rc, ru = float(rc), float(ru)
        f = 1 if ch == pair[0] else 0
        prob.append(pair)
        first.append(f)
        r1.append(rc if f else ru)
        r2.append(ru if f else rc)
        q0[pair] = (0.0, 0.0)
    return FeedbackTrials(prob, np.asarray(first, int), np.asarray(r1, float), np.asarray(r2, float), q0, issues)


_CPC_OPT = re.compile(r"Option (\w) delivers (.*?)\.\n")
_CPC_OUT = re.compile(r"(-?[\d.]+) points with (unknown|[\d.]+%?)(?: chance)?")
_CPC_TRIAL = re.compile(
    r"You press <<(\w)>>(?: and (gain|lose) (-?[\d.]+) points?\. You would have (gained|lost) (-?[\d.]+) points? "
    r"had you chosen option (\w)\.)?"
)


def _describe(desc: str) -> tuple[float, list[float]]:
    outs = _CPC_OUT.findall(desc)
    vals = [float(v) for v, _ in outs]
    probs = [None if p == "unknown" else float(p.rstrip("%")) / 100.0 for _, p in outs]
    if any(p is None for p in probs):  # ambiguous: probabilities unknown → uniform
        probs = [1.0 / len(vals)] * len(vals)
    return float(np.dot(vals, probs)), vals


def parse_cpc18(text: str) -> FeedbackTrials:
    prob, first, r1, r2, q0, issues = [], [], [], [], {}, []
    blocks = re.split(r"\n\n(?=Option \w delivers)", text)
    for k, blk in enumerate(blocks):
        opts = _CPC_OPT.findall(blk + "\n")
        if len(opts) != 2:
            continue
        (la, da), (lb, db) = opts
        ev_a, va = _describe(da)
        ev_b, vb = _describe(db)
        lo, hi = min(va + vb), max(va + vb)
        scale = (hi - lo) / 2.0 if hi > lo else 1.0
        mid = (hi + lo) / 2.0
        pair = (min(la, lb), max(la, lb))
        pid = (k, pair)
        ev = {la: (ev_a - mid) / scale, lb: (ev_b - mid) / scale}
        q0[pid] = (ev[pair[0]], ev[pair[1]])
        body = blk.split("\n", 2)[-1]
        for ch, gl, amt, gl2, amt2, other in _CPC_TRIAL.findall(body):
            if ch not in pair:
                issues.append("choice_not_in_pair")
                continue
            f = 1 if ch == pair[0] else 0
            prob.append(pid)
            first.append(f)
            if gl:
                rc = float(amt) * (1 if gl == "gain" else -1)
                ru = float(amt2) * (1 if gl2 == "gained" else -1)
                rc, ru = (rc - mid) / scale, (ru - mid) / scale
                r1.append(rc if f else ru)
                r2.append(ru if f else rc)
            else:
                r1.append(np.nan)
                r2.append(np.nan)
    return FeedbackTrials(prob, np.asarray(first, int), np.asarray(r1, float), np.asarray(r2, float), q0, issues)


def parse(text: str, experiment: str) -> FeedbackTrials:
    if experiment in GARCIA:
        return parse_garcia(text)
    if experiment == CPC18:
        return parse_cpc18(text)
    raise ValueError(f"unsupported experiment {experiment}")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def neg_log_lik(params, tr: FeedbackTrials) -> float:
    a_con, a_dis, beta, kappa = params
    q = {p: list(v) for p, v in tr.q0.items()}
    prev: dict = {}
    nll = 0.0
    for p, f, ra, rb in zip(tr.problem, tr.chose_first, tr.r_first, tr.r_second):
        qa, qb = q[p]
        stick = (1.0 if prev[p] == 1 else -1.0) if p in prev else 0.0
        p1 = 1.0 / (1.0 + np.exp(-np.clip(beta * (qa - qb) + kappa * stick, -50, 50)))
        nll -= np.log(max(p1 if f == 1 else 1.0 - p1, 1e-12))
        prev[p] = f
        if np.isnan(ra):
            continue
        rc, ru = (ra, rb) if f == 1 else (rb, ra)
        ic, iu = (0, 1) if f == 1 else (1, 0)
        dc = rc - q[p][ic]
        du = ru - q[p][iu]
        q[p][ic] += (a_con if dc > 0 else a_dis) * dc
        q[p][iu] += (a_dis if du > 0 else a_con) * du
    return nll


def neg_log_prior(params) -> float:
    """Weakly informative priors (MAP) that keep estimates off the parameter
    bounds: α ~ Beta(1.1, 1.1), β ~ Gamma(1.2, scale 5), κ ~ Normal(0, 1)."""
    a_con, a_dis, b, k = params
    eps = 1e-9
    return -(beta_dist.logpdf(min(max(a_con, eps), 1 - eps), 1.1, 1.1)
             + beta_dist.logpdf(min(max(a_dis, eps), 1 - eps), 1.1, 1.1)
             + gamma.logpdf(max(b, eps), 1.2, scale=5.0)
             + norm.logpdf(k, 0.0, 1.0))


def _neg_log_post(params, tr):
    return neg_log_lik(params, tr) + neg_log_prior(params)


def _multistart(fun, tr, rng, n_starts):
    starts = [(0.3, 0.3, 3.0, 0.0), (0.5, 0.1, 3.0, 0.3), (0.1, 0.5, 3.0, 0.3)]
    starts += [tuple(rng.uniform(lo, hi) for lo, hi in BOUNDS) for _ in range(n_starts - len(starts))]
    best = None
    for s in starts:
        res = minimize(fun, np.asarray(s), args=(tr,), method="L-BFGS-B", bounds=BOUNDS)
        if best is None or res.fun < best.fun:
            best = res
    return best


def fit_participant(tr: FeedbackTrials, seed: int = 0, n_starts: int = 10) -> dict[str, Any]:
    """Parameter estimates are MAP (see ``neg_log_prior``); the assessability
    test is a likelihood-ratio test on maximum-likelihood fits."""
    rng = np.random.default_rng(seed)
    ml = _multistart(neg_log_lik, tr, rng, n_starts)
    best = _multistart(_neg_log_post, tr, rng, n_starts)
    null_bounds = [(0.0, 0.0), (0.0, 0.0), BOUNDS[2], BOUNDS[3]]
    null = min((minimize(neg_log_lik, np.array([0.0, 0.0, b0, 0.0]), args=(tr,), method="L-BFGS-B",
                         bounds=null_bounds) for b0 in (0.0, 3.0)), key=lambda r: r.fun)
    lr = 2.0 * (null.fun - ml.fun)
    p_lr = float(chi2.sf(max(lr, 0.0), df=2))
    a_con, a_dis, beta, kappa = (float(x) for x in best.x)
    s = a_con + a_dis
    return {"alpha_con": a_con, "alpha_dis": a_dis, "beta": beta, "kappa": kappa,
            "nll_ml": float(ml.fun), "nll_no_learning": float(null.fun), "lr_p": p_lr,
            "learning_detected": bool(p_lr < LR_ALPHA),
            "asymmetry": (a_con - a_dis) / s if s > 1e-6 else float("nan"),
            "n_trials": len(tr.problem), "n_feedback_trials": tr.n_feedback}


def confirmation_asymmetry_to_intensity(a: float | None) -> float:
    if a is None or not np.isfinite(a):
        return float("nan")
    return continuous_to_ordinal(max(0.0, float(a)), CONFIRMATION_LEARNING_THRESHOLDS)


def label_participants(sessions: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(sessions.itertuples(index=False)):
        tr = feedback_only(parse(r.text, r.experiment))
        rec: dict[str, Any] = {"experiment": r.experiment, "participant": str(r.participant),
                               "parse_issues": ";".join(sorted(set(tr.issues))),
                               "n_trials": len(tr.problem), "n_feedback_trials": tr.n_feedback}
        if tr.issues or tr.n_feedback < MIN_FEEDBACK_TRIALS:
            rec.update({"learning_detected": False, "asymmetry": np.nan, "bias_confirmation": np.nan,
                        "bias_confirmation_intensity": np.nan,
                        "bias_confirmation_reason": (f"confirmation:unassessable:parse_issue_or_feedback_trials="
                                                     f"{tr.n_feedback}<{MIN_FEEDBACK_TRIALS}")})
            rows.append(rec)
            continue
        fit = fit_participant(tr, seed=seed + i)
        rec.update(fit)
        if not fit["learning_detected"] or not np.isfinite(fit["asymmetry"]):
            rec.update({"bias_confirmation": np.nan, "bias_confirmation_intensity": np.nan,
                        "bias_confirmation_reason": f"confirmation:unassessable:no_learning_signal(LR p={fit['lr_p']:.3f})"})
        else:
            a = fit["asymmetry"]
            rec.update({"bias_confirmation": float(a > 0),
                        "bias_confirmation_intensity": confirmation_asymmetry_to_intensity(a),
                        "bias_confirmation_reason": (
                            f"confirmation:asymmetry={a:.4f}(alpha_con={fit['alpha_con']:.3f},alpha_dis={fit['alpha_dis']:.3f},"
                            f"kappa={fit['kappa']:.3f},LR p={fit['lr_p']:.2g},n_feedback={tr.n_feedback})")})
        rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Parameter recovery
# ---------------------------------------------------------------------------


def simulate(params, tr: FeedbackTrials, rng: np.random.Generator) -> FeedbackTrials:
    """Re-simulate choices on the participant's own problems, drawing each
    option's outcome from that option's empirical outcome distribution in
    the participant's own feedback trials (true distributions are not in
    the transcript for garcia; for CPC18 they would be, but the same
    procedure is used for both)."""
    a_con, a_dis, beta, kappa = params
    pool: dict = {}
    for p, ra, rb in zip(tr.problem, tr.r_first, tr.r_second):
        if not np.isnan(ra):
            pool.setdefault((p, 0), []).append(ra)
            pool.setdefault((p, 1), []).append(rb)
    q = {p: list(v) for p, v in tr.q0.items()}
    prev, first, r1, r2 = {}, [], [], []
    for p, ra_obs in zip(tr.problem, tr.r_first):
        qa, qb = q[p]
        stick = (1.0 if prev[p] == 1 else -1.0) if p in prev else 0.0
        p1 = 1.0 / (1.0 + np.exp(-np.clip(beta * (qa - qb) + kappa * stick, -50, 50)))
        f = int(rng.random() < p1)
        prev[p] = f
        first.append(f)
        if np.isnan(ra_obs) or (p, 0) not in pool:
            r1.append(np.nan)
            r2.append(np.nan)
            continue
        ra = rng.choice(pool[(p, 0)])
        rb = rng.choice(pool[(p, 1)])
        r1.append(ra)
        r2.append(rb)
        rc, ru = (ra, rb) if f == 1 else (rb, ra)
        ic, iu = (0, 1) if f == 1 else (1, 0)
        dc, du = rc - q[p][ic], ru - q[p][iu]
        q[p][ic] += (a_con if dc > 0 else a_dis) * dc
        q[p][iu] += (a_dis if du > 0 else a_con) * du
    return FeedbackTrials(list(tr.problem), np.asarray(first, int), np.asarray(r1, float),
                          np.asarray(r2, float), tr.q0, [])


def parameter_recovery(labeled: pd.DataFrame, sessions: pd.DataFrame, seed: int = 321) -> dict[str, Any]:
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    texts = {(r.experiment, str(r.participant)): r.text for r in sessions.itertuples(index=False)}
    ta, ra, tl, rl = [], [], [], []
    for i, r in enumerate(labeled[labeled["bias_confirmation"].notna()].itertuples(index=False)):
        tr = feedback_only(parse(texts[(r.experiment, r.participant)], r.experiment))
        sim = simulate((r.alpha_con, r.alpha_dis, r.beta, r.kappa), tr, rng)
        fit = fit_participant(sim, seed=seed + i, n_starts=6)
        ta.append(r.asymmetry)
        ra.append(fit["asymmetry"])
        tl.append(r.bias_confirmation)
        rl.append(float(fit["asymmetry"] > 0) if np.isfinite(fit["asymmetry"]) else np.nan)
    ta, ra = np.asarray(ta), np.asarray(ra)
    ok = np.isfinite(ra)
    return {
        "n_simulated": int(len(ta)),
        "asymmetry_pearson_r": float(np.corrcoef(ta[ok], ra[ok])[0, 1]) if ok.sum() > 2 else None,
        "asymmetry_spearman_r": float(spearmanr(ta[ok], ra[ok]).statistic) if ok.sum() > 2 else None,
        "label_agreement": float(np.mean(np.asarray(tl)[ok] == np.asarray(rl)[ok])) if ok.any() else None,
        "intensity_exact_agreement": float(np.mean([confirmation_asymmetry_to_intensity(a) ==
                                                    confirmation_asymmetry_to_intensity(b)
                                                    for a, b in zip(ta[ok], ra[ok])])) if ok.any() else None,
    }


# ---------------------------------------------------------------------------
# Four-learning-rate model: confirmation vs positivity (population-level check)
# ---------------------------------------------------------------------------
# Palminteri et al. (2017) separate factual (F) and counterfactual (CF)
# learning rates for positive (+) and negative (−) prediction errors.
#   confirmation bias predicts  α_F+ > α_F−  AND  α_CF− > α_CF+
#   positivity  bias predicts   α_F+ > α_F−  AND  α_CF+ > α_CF−
# This model has 6 parameters, so it is used only for a GROUP-level test,
# not for individual labels.

BOUNDS4 = [(0.0, 1.0)] * 4 + [(0.0, 30.0), (-5.0, 5.0)]


def neg_log_lik4(params, tr: FeedbackTrials) -> float:
    fp, fn, cp, cn, beta, kappa = params
    q = {p: list(v) for p, v in tr.q0.items()}
    prev: dict = {}
    nll = 0.0
    for p, f, ra, rb in zip(tr.problem, tr.chose_first, tr.r_first, tr.r_second):
        qa, qb = q[p]
        stick = (1.0 if prev[p] == 1 else -1.0) if p in prev else 0.0
        p1 = 1.0 / (1.0 + np.exp(-np.clip(beta * (qa - qb) + kappa * stick, -50, 50)))
        nll -= np.log(max(p1 if f == 1 else 1.0 - p1, 1e-12))
        prev[p] = f
        if np.isnan(ra):
            continue
        rc, ru = (ra, rb) if f == 1 else (rb, ra)
        ic, iu = (0, 1) if f == 1 else (1, 0)
        dc, du = rc - q[p][ic], ru - q[p][iu]
        q[p][ic] += (fp if dc > 0 else fn) * dc
        q[p][iu] += (cp if du > 0 else cn) * du
    return nll


def _neg_log_post4(params, tr):
    fp, fn, cp, cn, b, k = params
    eps = 1e-9
    lp = sum(beta_dist.logpdf(min(max(a, eps), 1 - eps), 1.1, 1.1) for a in (fp, fn, cp, cn))
    lp += gamma.logpdf(max(b, eps), 1.2, scale=5.0) + norm.logpdf(k, 0.0, 1.0)
    return neg_log_lik4(params, tr) - lp


def fit_four_alpha(tr: FeedbackTrials, seed: int = 0, n_starts: int = 6) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    starts = [(0.3, 0.3, 0.3, 0.3, 3.0, 0.0)]
    starts += [tuple(rng.uniform(lo, hi) for lo, hi in BOUNDS4) for _ in range(n_starts - 1)]
    best = min((minimize(_neg_log_post4, np.asarray(s), args=(tr,), method="L-BFGS-B", bounds=BOUNDS4)
                for s in starts), key=lambda r: r.fun)
    fp, fn, cp, cn, b, k = (float(x) for x in best.x)
    return {"alpha_f_pos": fp, "alpha_f_neg": fn, "alpha_cf_pos": cp, "alpha_cf_neg": cn, "beta4": b, "kappa4": k}


def confirmation_vs_positivity(four: pd.DataFrame) -> dict[str, Any]:
    """Wilcoxon signed-rank tests on factual and counterfactual asymmetries."""
    from scipy.stats import wilcoxon

    d_f = four["alpha_f_pos"] - four["alpha_f_neg"]
    d_cf = four["alpha_cf_neg"] - four["alpha_cf_pos"]   # > 0 = confirmatory direction
    out = {"n": int(len(four))}
    for name, d in (("factual_pos_minus_neg", d_f), ("counterfactual_neg_minus_pos", d_cf)):
        d = d.dropna()
        out[name] = {"median": float(d.median()), "share_positive": float((d > 0).mean()),
                     "wilcoxon_p": float(wilcoxon(d).pvalue) if len(d) >= 10 and (d != 0).any() else None}
    f, c = out["factual_pos_minus_neg"]["median"], out["counterfactual_neg_minus_pos"]["median"]
    out["pattern"] = ("confirmation (both asymmetries in confirmatory direction)" if f > 0 and c > 0 else
                      "positivity (counterfactual asymmetry reversed)" if f > 0 and c < 0 else "mixed/other")
    return out


def feedback_only(tr: FeedbackTrials) -> FeedbackTrials:
    """Keep only trials with feedback (the label must not depend on the
    no-feedback choices, which are reserved as non-leaky model inputs)."""
    m = ~np.isnan(tr.r_first)
    return FeedbackTrials([p for p, k in zip(tr.problem, m) if k], tr.chose_first[m], tr.r_first[m],
                          tr.r_second[m], tr.q0, list(tr.issues))


def label_one(args) -> dict[str, Any]:
    """Picklable single-participant worker: label + 4-α fit."""
    experiment, participant, text, seed = args
    df = pd.DataFrame([{"experiment": experiment, "participant": participant, "text": text}])
    rec = label_participants(df, seed=seed).iloc[0].to_dict()
    if np.isfinite(rec.get("bias_confirmation", np.nan)):
        rec.update(fit_four_alpha(feedback_only(parse(text, experiment)), seed=seed))
    return rec


def recover_one(args) -> dict[str, Any]:
    """Picklable parameter-recovery worker for one labeled participant."""
    experiment, text, params, seed = args
    tr = feedback_only(parse(text, experiment))
    sim = simulate(params, tr, np.random.default_rng(seed))
    fit = fit_participant(sim, seed=seed, n_starts=6)
    return {"asymmetry_recovered": fit["asymmetry"], "learning_detected_recovered": fit["learning_detected"]}
