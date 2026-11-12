"""Tests for the real-data anchoring / framing / confirmation work.

All transcripts are small hand-written fixtures in the exact Psych-101
formats (verified against the real files); they are not data."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biasformer import confirmation_features as cfeat
from biasformer import psych101_anchoring as anch
from biasformer import psych101_confirmation as conf
from biasformer.bias_intensity import CONFIRMATION_LEARNING_THRESHOLDS
from biasformer.bias_observations import (
    OBSERVATION_COLUMNS,
    anchoring_observations,
    make_observation,
    observations_frame,
)

NAN = float("nan")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


# ---------------------------------------------------------------------------
# Confirmation: parsers
# ---------------------------------------------------------------------------

def garcia_line(a, b, ch, rc, ru):
    other = b if ch == a else a
    return (f"You can choose between option {a} and option {b}. You press <<{ch}>> and get {rc} points. "
            f"You would have gotten {ru} points had you chosen option {other} instead. ")


GARCIA_PART2 = ("You can choose between option Q and the following option by pressing button I: "
                "-1.0 point with 80.0% chance and 1.0 point with 20.0% chance. You press <<Q>>.\n"
                "You can choose between option Q and the following option by pressing button I: "
                "-1.0 point with 10.0% chance and 1.0 point with 90.0% chance. You press <<I>>.\n"
                "You can choose between option L and the following option by pressing button I: "
                "-1.0 point with 50.0% chance and 1.0 point with 50.0% chance. You press <<I>>.\n"
                "Q: What are the odds that option Q gives 1.0 points? A: <<70.0>>%.\n"
                "Q: What are the odds that option L gives 1.0 points? A: <<30.0>>%.\n")


class TestConfirmationParsers:
    def test_garcia_canonical_order_and_outcomes(self):
        t = "\n".join([garcia_line("Q", "L", "Q", 1.0, -1.0), garcia_line("L", "Q", "Q", -1.0, 1.0)]) + "\n" + GARCIA_PART2
        tr = conf.parse_garcia(t)
        assert tr.issues == [] and len(tr.problem) == 2 and tr.problem[0] == ("L", "Q")
        # canonical first option is L: trial 1 chose Q (second) → r_first = forgone (L) = -1, r_second = chosen = 1
        assert list(tr.chose_first) == [0, 0]
        assert list(tr.r_first) == [-1.0, 1.0] and list(tr.r_second) == [1.0, -1.0]

    def test_cpc18_rescaling_q0_and_no_feedback(self):
        t = ("You will encounter a series of gambling problems.\n\n"
             "Option F delivers 10 points with 50.0% chance, 30 points with 50.0% chance.\n"
             "Option X delivers -10 points with 100.0% chance.\n"
             "You press <<X>>.\n"
             "You press <<F>> and gain 30 points. You would have lost 10 points had you chosen option X.\n")
        tr = conf.parse_cpc18(t)
        assert len(tr.problem) == 2 and tr.n_feedback == 1
        assert np.isnan(tr.r_first[0])
        # range [-10, 30] → mid 10, scale 20; F = canonical first ('F' < 'X')
        (qf, qx), = tr.q0.values()
        assert math.isclose(qf, (20 - 10) / 20) and math.isclose(qx, (-10 - 10) / 20)
        assert math.isclose(tr.r_first[1], 1.0) and math.isclose(tr.r_second[1], -1.0)
        fb = conf.feedback_only(tr)
        assert len(fb.problem) == 1 and fb.n_feedback == 1

    def test_inconsistent_trial_flagged(self):
        tr = conf.parse_garcia("You can choose between option Q and option L. You press <<Z>> and get 1.0 points. "
                               "You would have gotten 1.0 points had you chosen option L instead.")
        assert tr.issues


# ---------------------------------------------------------------------------
# Confirmation: model behaviour
# ---------------------------------------------------------------------------

def simulated_garcia(a_con, a_dis, beta=6.0, kappa=0.0, n=240, seed=0):
    rng = np.random.default_rng(seed)
    pairs = [("A", "B", 0.75, 0.25), ("C", "D", 0.25, 0.75), ("E", "F", 0.75, 0.75), ("G", "H", 0.25, 0.25)]
    probs = {}
    prob_seq, first = [], []
    for i in range(n):
        a, b, pa, pb = pairs[rng.integers(0, 4)]
        prob_seq.append((a, b))
        probs[((a, b), 0)] = pa
        probs[((a, b), 1)] = pb
    tr = conf.FeedbackTrials(prob_seq, np.zeros(n, int), np.zeros(n), np.zeros(n), {p: (0.0, 0.0) for p in prob_seq})
    # simulate() draws outcomes from the empirical pool of the given trials: seed the pool with the true rates
    tr.r_first = np.where(rng.random(n) < np.asarray([probs[(p, 0)] for p in prob_seq]), 1.0, -1.0)
    tr.r_second = np.where(rng.random(n) < np.asarray([probs[(p, 1)] for p in prob_seq]), 1.0, -1.0)
    return conf.simulate((a_con, a_dis, beta, kappa), tr, rng)


class TestConfirmationModel:
    def test_recovers_sign(self):
        for (ac, ad), sign in [((0.5, 0.05), 1), ((0.05, 0.5), -1)]:
            fit = conf.fit_participant(simulated_garcia(ac, ad, seed=2), n_starts=5)
            assert fit["learning_detected"] and np.sign(fit["asymmetry"]) == sign

    def test_no_learning_is_unassessable(self):
        rng = np.random.default_rng(5)
        lines = [garcia_line("Q", "L", rng.choice(["Q", "L"]), rng.choice([1.0, -1.0]), rng.choice([1.0, -1.0]))
                 for _ in range(120)]
        df = pd.DataFrame({"experiment": ["garcia2023experiential/exp1.csv"], "participant": ["0"],
                           "text": ["\n".join(lines)]})
        out = conf.label_participants(df)
        assert np.isnan(out.iloc[0].bias_confirmation) and np.isnan(out.iloc[0].bias_confirmation_intensity)
        assert "unassessable" in out.iloc[0].bias_confirmation_reason

    def test_too_few_feedback_trials_unassessable(self):
        df = pd.DataFrame({"experiment": ["garcia2023experiential/exp1.csv"], "participant": ["0"],
                           "text": [garcia_line("Q", "L", "Q", 1.0, -1.0) * 5]})
        out = conf.label_participants(df)
        assert "feedback_trials=" in out.iloc[0].bias_confirmation_reason

    def test_map_prior_keeps_estimates_inside_bounds(self):
        fit = conf.fit_participant(simulated_garcia(0.3, 0.3, beta=8, seed=9), n_starts=5)
        assert 0 < fit["alpha_con"] < 1 and 0 < fit["alpha_dis"] < 1 and fit["beta"] < 29.9

    def test_intensity_scale(self):
        assert CONFIRMATION_LEARNING_THRESHOLDS == (1e-9, 0.10, 0.30, 0.60)
        f = conf.confirmation_asymmetry_to_intensity
        assert [f(x) for x in (-0.3, 0.05, 0.2, 0.4, 0.9)] == [0.0, 1.0, 2.0, 3.0, 4.0]
        assert math.isnan(f(NAN))

    def test_confirmation_vs_positivity_pattern(self):
        rng = np.random.default_rng(0)
        n = 40
        conf_like = pd.DataFrame({"alpha_f_pos": rng.uniform(.4, .6, n), "alpha_f_neg": rng.uniform(.1, .3, n),
                                  "alpha_cf_pos": rng.uniform(.1, .3, n), "alpha_cf_neg": rng.uniform(.4, .6, n)})
        assert conf.confirmation_vs_positivity(conf_like)["pattern"].startswith("confirmation")
        pos_like = conf_like.rename(columns={"alpha_cf_pos": "alpha_cf_neg", "alpha_cf_neg": "alpha_cf_pos"})
        assert conf.confirmation_vs_positivity(pos_like)["pattern"].startswith("positivity")


# ---------------------------------------------------------------------------
# Non-leaky features
# ---------------------------------------------------------------------------

class TestFeatures:
    def test_garcia_features_use_only_parts_2_3(self):
        t = garcia_line("Q", "L", "Q", 1.0, -1.0) * 3 + "\n" + GARCIA_PART2
        f = cfeat.features_for("garcia2023experiential/exp1.csv", t)
        assert f["g_p2_n"] == 3 and math.isclose(f["g_p2_learned_choice_rate"], 1 / 3)
        assert f["g_p3_n"] == 2 and math.isclose(f["g_p3_mean"], 0.5) and math.isclose(f["g_p3_extremeness"], 0.4)
        assert f["fam_garcia"] == 1.0 and np.isnan(f["c_nf_n"])
        # changing part-1 outcomes must not change any feature
        t2 = garcia_line("Q", "L", "L", -1.0, 1.0) * 3 + "\n" + GARCIA_PART2
        f2 = cfeat.features_for("garcia2023experiential/exp1.csv", t2)
        assert all((a == b) or (np.isnan(a) and np.isnan(b)) for a, b in zip(f.values(), f2.values()))

    def test_leak_guard(self):
        with pytest.raises(AssertionError):
            cfeat.assert_segment_free_of_label_trials(garcia_line("Q", "L", "Q", 1.0, -1.0))

    def test_cpc18_features_ignore_feedback_trials(self):
        base = ("intro\n\nOption F delivers 10 points with 50.0% chance, 30 points with 50.0% chance.\n"
                "Option X delivers 0 points with 100.0% chance.\n"
                "You press <<F>>.\nYou press <<X>>.\n")
        fb1 = "You press <<X>> and gain 0 points. You would have gained 30 points had you chosen option F.\n"
        fb2 = "You press <<F>> and gain 10 points. You would have gained 0 points had you chosen option X.\n"
        f1 = cfeat.features_for("plonsky2018when/exp1.csv", base + fb1)
        f2 = cfeat.features_for("plonsky2018when/exp1.csv", base + fb2)
        assert f1["c_nf_n"] == 2 and f1["c_nf_higher_ev"] == 0.5 and f1["c_nf_switch"] == 1.0
        assert {k: v for k, v in f1.items() if v == v} == {k: v for k, v in f2.items() if v == v}

    def test_to_matrix_uses_train_means_and_indicators(self):
        rows = [cfeat.features_for("plonsky2018when/exp1.csv",
                                   "x\n\nOption F delivers 1 points with 100.0% chance.\nOption X delivers 0 points with 100.0% chance.\nYou press <<F>>.\n")]
        X, means = cfeat.to_matrix(rows)
        assert X.shape == (1, 2 * len(cfeat.FEATURE_NAMES)) and np.isfinite(X).all()
        X2, _ = cfeat.to_matrix(rows, {k: 7.0 for k in cfeat.FEATURE_NAMES})
        assert X2[0, cfeat.FEATURE_NAMES.index("g_p3_mean")] == 7.0


# ---------------------------------------------------------------------------
# Anchoring
# ---------------------------------------------------------------------------

def zhu_text(values: list[tuple[str, float]]) -> str:
    return "\n".join(f"What is the probability that the weather will be {q} on a random day in England? "
                     f"You estimate <<{v:g}>>%." for q, v in values)


def anchored_sequence(b, n_rep=3, seed=0):
    rng = np.random.default_rng(seed)
    queries = [f"{w}" for w in ("icy", "frosty", "normal", "typical", "cloudy", "windy", "rainy", "cold")]
    truth = {q: rng.uniform(20, 80) for q in queries}
    order = [q for _ in range(n_rep) for q in rng.permutation(queries)]
    out, prev = [], None
    for q in order:
        y = truth[q] + rng.normal(0, 5)
        if prev is not None:
            y = y + b * (prev - truth[q])
        y = float(np.clip(y, 0, 100))
        out.append((q, y))
        prev = y
    return out


class TestAnchoring:
    def test_terms_and_unrelated_filter(self):
        assert anch._terms("icy and not frosty") == frozenset({"icy", "frosty"})
        assert anch._terms("icy|frosty") == frozenset({"icy", "frosty"})
        seq = anch.parse_sequence(zhu_text([("icy", 20), ("icy and frosty", 10), ("normal", 50)]))
        assert len(anch.transitions(seq, 1, unrelated_only=True)) == 1      # only icy-and-frosty → normal
        assert len(anch.transitions(seq, 1, unrelated_only=False)) == 2

    def test_slope_recovers_assimilation_and_null(self):
        seqs_anch = [anchored_sequence(0.4, n_rep=6, seed=s) for s in range(20)]
        seqs_null = [anchored_sequence(0.0, n_rep=6, seed=s) for s in range(20)]
        pt_a = anch.participant_table(pd.DataFrame({"experiment": "zhu2020bayesian/exp1.csv",
                                                    "participant": [str(i) for i in range(20)],
                                                    "text": [zhu_text(s) for s in seqs_anch]}))
        pt_n = anch.participant_table(pd.DataFrame({"experiment": "zhu2020bayesian/exp1.csv",
                                                    "participant": [str(i) for i in range(20)],
                                                    "text": [zhu_text(s) for s in seqs_null]}))
        pa = anch.population_effect(pt_a, n_boot=100)
        pn = anch.population_effect(pt_n, n_boot=100)
        assert pa["lag1_slope"] > 0.2 and pa["lag1_ci95"][0] > 0
        assert abs(pn["lag1_slope"]) < 0.1
        assert pa["lag1_minus_lag2"] > 0
        assert set(anch.reliability(pt_a)) >= {"split_half_r", "spearman_brown", "individual_labels_released"}

    def test_insufficient_data(self):
        assert math.isnan(anch.fe_slope([("q", 1.0, 2.0, 0.1)])[0])


# ---------------------------------------------------------------------------
# Observation schema
# ---------------------------------------------------------------------------

def _obs(**over):
    base = dict(participant_id="1", experiment_id="e", decision_id="d", bias="confirmation", label=1.0, intensity=2.0,
                evidence="x", condition="c", method="m", assessable=True, reason="r", level="individual")
    base.update(over)
    return base


class TestObservations:
    def test_valid_and_invalid(self):
        assert make_observation(**_obs())["label"] == 1.0
        with pytest.raises(ValueError):                         # unassessable must not be 0
            make_observation(**_obs(assessable=False, label=0.0, intensity=0.0))
        with pytest.raises(ValueError):                         # unassessable needs a reason
            make_observation(**_obs(assessable=False, label=NAN, intensity=NAN, reason=""))
        with pytest.raises(ValueError):                         # label/intensity consistency
            make_observation(**_obs(label=0.0, intensity=2.0))
        with pytest.raises(ValueError):
            make_observation(**{k: v for k, v in _obs().items() if k != "method"})

    def test_frame_and_anchoring_release_guard(self):
        fits = pd.DataFrame([{"experiment": "garcia2023experiential/exp1.csv", "participant": "0", "bias_confirmation": NAN,
                              "bias_confirmation_intensity": NAN, "bias_confirmation_reason": "confirmation:unassessable:x",
                              "n_feedback_trials": 5}])
        pt = pd.DataFrame([{"experiment": "zhu2020bayesian/exp1.csv", "participant": "3", "anchoring_slope_lag1": 0.1,
                            "anchoring_slope_lag2": 0.0, "n_unrelated_transitions": 50}])
        obs = observations_frame(fits, pt, anchoring_released=False, framing_experiments=["ruggeri2022globalizability/exp1.csv"])
        assert list(obs.columns) == OBSERVATION_COLUMNS
        assert set(obs["bias"]) == {"confirmation", "anchoring", "framing"}
        assert not obs["assessable"].any() and obs["label"].isna().all()
        with pytest.raises(NotImplementedError):
            anchoring_observations(pt, released=True)


# ---------------------------------------------------------------------------
# Framing audit
# ---------------------------------------------------------------------------

def test_ruggeri_audit_detects_deterministic_items():
    from build_three_bias_dataset import ruggeri_audit

    def item(verb, ch):
        return (f"You have the choice between {verb} 500$ immediately (press G) or {verb} 600$ in one year (press C). "
                f"You press <<{ch}>>.")
    s = pd.DataFrame({"text": ["\n".join([item("wait", "C"), item("receiving", "G")]),
                               "\n".join([item("wait", "C"), item("receiving", "C")])]})
    out = ruggeri_audit(s)["responses_by_item_verb"]
    assert out["wait"]["share_first"] == 0.0 and out["receiving"]["share_first"] == 0.5
