"""Tests for the expanded bias library: registry, conjunction fallacy,
optimism (asymmetric learning), recency, and configurable heads.

Transcripts here are small hand-written fixtures in the exact Psych-101
formats (not data)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from biasformer import bias_intensity as bi
from biasformer import psych101_asymmetric_learning as opt
from biasformer import psych101_conjunction as conj
from biasformer import psych101_recency as rec
from biasformer.bias_registry import (
    EXTENDED_BIAS_NAMES,
    FEASIBILITY_COLUMNS,
    REAL_DATA_BIASES,
    REGISTRY,
    feasibility_rows,
    intensity_documentation,
)

NAN = float("nan")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_real_biases_have_experiments_and_modules(self):
        assert set(REAL_DATA_BIASES) == {"overconfidence", "optimism", "conjunction_fallacy"}
        for b in REAL_DATA_BIASES:
            assert REGISTRY[b].experiments and REGISTRY[b].module.startswith("biasformer.")

    def test_thresholds_are_the_module_constants(self):
        assert REGISTRY["overconfidence"].thresholds == bi.OVERCONFIDENCE_THRESHOLDS
        assert REGISTRY["optimism"].thresholds == bi.OPTIMISM_THRESHOLDS
        assert REGISTRY["conjunction_fallacy"].thresholds == bi.CONJUNCTION_THRESHOLDS
        for s in REGISTRY.values():
            assert list(s.thresholds) == sorted(s.thresholds) and len(s.level_meaning) == 5

    def test_extended_names_keep_original_order(self):
        assert EXTENDED_BIAS_NAMES[:4] == ["anchoring", "framing", "confirmation", "overconfidence"]
        assert "recency" not in EXTENDED_BIAS_NAMES  # population-only: no model output

    def test_feasibility_matrix_complete(self):
        rows = feasibility_rows()
        assert all(set(r) == set(FEASIBILITY_COLUMNS) for r in rows)
        names = " ".join(r["bias"] for r in rows)
        for cand in ["loss aversion", "status quo", "sunk cost", "hindsight", "recency", "negativity",
                     "bandwagon", "base-rate", "optimism", "ambiguity", "endowment", "planning",
                     "choice-supportive", "availability", "representativeness"]:
            assert cand in names, cand

    def test_intensity_documentation(self):
        doc = pd.DataFrame(intensity_documentation())
        assert set(doc["bias"]) == set(EXTENDED_BIAS_NAMES)
        assert (doc.groupby("bias").size() == 5).all()


# ---------------------------------------------------------------------------
# Conjunction fallacy
# ---------------------------------------------------------------------------

def zhu_transcript(est: dict[str, list[float]]) -> str:
    lines = ["You have to estimate the probability of a series of weather-related queries."]
    for rep in range(3):
        for ev, vals in est.items():
            lines.append(f"What is the probability that the weather will be {ev} on a random day in England? "
                         f"You estimate <<{vals[rep]:g}>>%.")
    lines.append("If the weather in England is icy on a random day, what is the probability that the weather "
                 "will also be frosty on the same day? You estimate <<70>>%.")
    return "\n".join(lines)


def coherent_events(conj_shift=0.0, disj_shift=0.0):
    m = {"icy": 30, "frosty": 40, "not icy": 70, "not frosty": 60}
    est = {k: [v] * 3 for k, v in m.items()}
    for x, y in [("icy", "frosty"), ("icy", "not frosty"), ("not icy", "frosty"), ("not icy", "not frosty")]:
        est[f"{x} and {y}"] = [min(m[x], m[y]) - 10 + conj_shift] * 3
        est[f"{x} or {y}"] = [max(m[x], m[y]) + 10 - disj_shift] * 3
    return est


def zhu_sessions(*ests):
    return pd.DataFrame({"experiment": "zhu2020bayesian/exp1.csv",
                         "participant": [str(i) for i in range(len(ests))],
                         "text": [zhu_transcript(e) for e in ests]})


class TestConjunction:
    def test_coherent_participant_is_negative(self):
        out = conj.label_participants(zhu_sessions(coherent_events()))
        r = out.iloc[0]
        assert r.n_tests == 8 and r.n_conjunction_tests == 4 and r.n_disjunction_tests == 4
        assert math.isclose(r.extension_excess_raw, -0.10)
        assert r.bias_conjunction_fallacy == 0.0 and r.bias_conjunction_fallacy_intensity == 0.0

    def test_violating_participant_positive_with_intensity(self):
        # conjunctions 15 pp above the bound, disjunctions 15 pp below it → mean excess +0.15 (level 3)
        out = conj.label_participants(zhu_sessions(coherent_events(conj_shift=25, disj_shift=25)))
        r = out.iloc[0]
        assert math.isclose(r.extension_excess_raw, 0.15)
        assert r.bias_conjunction_fallacy == 1.0 and r.bias_conjunction_fallacy_intensity == 3.0

    def test_conditionals_are_ignored(self):
        est, _ = conj.parse_estimates(zhu_transcript(coherent_events()))
        assert not any("|" in k or "If the weather" in k for k in est)

    def test_too_few_tests_unassessable(self):
        e = {k: v for k, v in coherent_events().items() if " or " not in k}
        e = {k: v for k, v in e.items() if k not in ("not icy and not frosty", "not icy and frosty")}
        out = conj.label_participants(zhu_sessions(e))
        assert np.isnan(out.iloc[0].bias_conjunction_fallacy)
        assert "unassessable" in out.iloc[0].bias_conjunction_fallacy_reason

    def test_out_of_range_estimate_unassessable(self):
        e = coherent_events()
        e["icy"] = [30, 130, 30]
        out = conj.label_participants(zhu_sessions(e))
        assert np.isnan(out.iloc[0].bias_conjunction_fallacy)

    def test_repetition_reliability(self):
        rng = np.random.default_rng(0)
        true = rng.normal(0.05, 0.05, 50)
        df = pd.DataFrame({f"extension_excess_rep{i}": true + rng.normal(0, 0.01, 50) for i in (1, 2, 3)})
        res = conj.repetition_reliability(df)
        assert res["spearman_brown"] > 0.9


# ---------------------------------------------------------------------------
# Optimism (asymmetric RL)
# ---------------------------------------------------------------------------

def lefebvre_transcript(trials) -> str:
    lines = ["You are going to visit four different casinos (named 1, 2, 3, and 4) 24 times each."]
    for c, a, b, ch, r in trials:
        lines.append(f"You go to casino {c}. You can choose between machines {a} and {b}. "
                     f"You press <<{ch}>> and receive {r} points.")
    return "\n".join(lines)


def simulate_transcript(a_pos, a_neg, beta, kappa, n_visits=60, seed=0):
    rng = np.random.default_rng(seed)
    pairs = {1: ("B", "C"), 2: ("F", "I"), 3: ("L", "J"), 4: ("P", "T")}
    probs = {1: (0.25, 0.25), 2: (0.25, 0.75), 3: (0.75, 0.25), 4: (0.75, 0.75)}
    casinos = rng.permutation(np.repeat([1, 2, 3, 4], n_visits))
    tr = opt.Trials(casinos, np.zeros(len(casinos), int), np.zeros(len(casinos)), {}, 0.5, [])
    p_reward = {}
    for c in (1, 2, 3, 4):
        srt = tuple(sorted(pairs[c]))
        p_first = probs[c][pairs[c].index(srt[0])]
        p_second = probs[c][pairs[c].index(srt[1])]
        p_reward[(c, 1)], p_reward[(c, 0)] = p_first, p_second
    sim = opt.simulate((a_pos, a_neg, beta, kappa), tr, p_reward, rng)
    rows = []
    for c, f, r in zip(sim.casino, sim.chose_first, sim.reward):
        srt = sorted(pairs[c])
        rows.append((c, *pairs[c], srt[0] if f == 1 else srt[1], 0.5 if r == 1.0 else 0.0))
    return lefebvre_transcript(rows)


class TestOptimism:
    def test_parse(self):
        t = lefebvre_transcript([(3, "B", "C", "C", 0.5), (3, "C", "B", "B", 0.0), (1, "F", "I", "F", 0.5)])
        tr = opt.parse_transcript(t, "lefebvre2017behavioural/exp1.csv")
        assert tr.issues == [] and list(tr.casino) == [3, 3, 1]
        assert list(tr.chose_first) == [0, 1, 1]          # canonical order: sorted letters
        assert list(tr.reward) == [1.0, 0.0, 1.0] and tr.q0 == 0.5

    def test_exp2_rescaling(self):
        tr = opt.parse_transcript(lefebvre_transcript([(1, "G", "A", "G", -0.5), (1, "G", "A", "A", 0.5)]),
                                  "lefebvre2017behavioural/exp2.csv")
        assert list(tr.reward) == [-1.0, 1.0] and tr.q0 == 0.0

    def test_choice_outside_pair_flagged(self):
        tr = opt.parse_transcript(lefebvre_transcript([(1, "G", "A", "Z", 0.5)]), "lefebvre2017behavioural/exp1.csv")
        assert tr.issues

    def test_recovers_optimistic_and_pessimistic_learners(self):
        for (ap, an), sign in [((0.6, 0.05), 1), ((0.05, 0.6), -1)]:
            text = simulate_transcript(ap, an, 8.0, 0.0, n_visits=80, seed=1)
            fit = opt.fit_participant(opt.parse_transcript(text, "lefebvre2017behavioural/exp1.csv"), n_starts=6)
            assert fit["learning_detected"]
            assert np.sign(fit["asymmetry"]) == sign

    def test_random_chooser_is_unassessable(self):
        rng = np.random.default_rng(3)
        trials = [(c, "B", "C", rng.choice(["B", "C"]), rng.choice([0.0, 0.5]))
                  for c in rng.integers(1, 5, 96)]
        df = pd.DataFrame({"experiment": ["lefebvre2017behavioural/exp1.csv"], "participant": ["0"],
                           "text": [lefebvre_transcript(trials)]})
        out = opt.label_participants(df)
        assert np.isnan(out.iloc[0].bias_optimism)
        assert "no_learning_signal" in out.iloc[0].bias_optimism_reason

    def test_intensity_mapping(self):
        assert opt.optimism_asymmetry_to_intensity(-0.4) == 0.0
        assert opt.optimism_asymmetry_to_intensity(0.05) == 1.0
        assert opt.optimism_asymmetry_to_intensity(0.2) == 2.0
        assert opt.optimism_asymmetry_to_intensity(0.45) == 3.0
        assert opt.optimism_asymmetry_to_intensity(0.9) == 4.0
        assert np.isnan(opt.optimism_asymmetry_to_intensity(NAN))


# ---------------------------------------------------------------------------
# Recency (population only)
# ---------------------------------------------------------------------------

def sampling_block(k_vals, d_vals, choice, stop="X"):
    lines = [f"You press <<K>> and observe {v} points." for v in k_vals]
    lines += [f"You press <<D>> and observe {v} points." for v in d_vals]
    lines.append(f"You press <<{stop}>> to stop sampling and then press <<{choice}>>.")
    return "\n".join(lines)


class TestRecency:
    def test_discordant_follow_late(self):
        # K: early 0,0 late 4,4 ; D: 3,3,3,3 → early favours D, late favours K
        res = rec.classify_problem(sampling_block([0, 0, 4, 4], [3, 3, 3, 3], "K"))
        assert res["status"] == "discordant" and res["follow_late"] == 1
        res = rec.classify_problem(sampling_block([0, 0, 4, 4], [3, 3, 3, 3], "D", stop="N"))
        assert res["follow_late"] == 0

    def test_concordant_and_ties(self):
        assert rec.classify_problem(sampling_block([4, 4, 4, 4], [3, 3, 3, 3], "K"))["status"] == "concordant"
        assert rec.classify_problem(sampling_block([3, 3, 4, 4], [3, 3, 3, 3], "K"))["status"] == "unusable"
        assert rec.classify_problem(sampling_block([4], [3, 3], "K"))["status"] == "unusable"

    def test_alternative_final_wording(self):
        b = "\n".join([f"You press <<K>> and observe {v} points." for v in (0, 0, 4, 4)] +
                      [f"You press <<D>> and observe {v} points." for v in (3, 3, 3, 3)] +
                      ["You are asked to choose one lottery for real and you press <<K>>."])
        assert rec.classify_problem(b)["follow_late"] == 1

    def test_population_and_reliability(self):
        blocks = [sampling_block([0, 0, 4, 4], [3, 3, 3, 3], "K")] * 6 + \
                 [sampling_block([0, 0, 4, 4], [3, 3, 3, 3], "D")] * 2
        text = "intro" + "".join("You encounter a new choice problem:\n" + b + "\n" for b in blocks)
        df = pd.DataFrame({"experiment": [rec.EXPERIMENT] * 6, "participant": list("abcdef"), "text": [text] * 6})
        pdf = rec.participant_sequences(df)
        assert (pdf["n_discordant"] == 8).all() and math.isclose(pdf["recency_index"].iloc[0], 0.75)
        pop = rec.population_effect(pdf)
        assert pop["n_discordant_problems"] == 48 and math.isclose(pop["p_follow_late"], 0.75)
        rel = rec.split_half_reliability(pdf, 8)
        assert rel["n"] == 6 and rel["split_half_r"] is None  # identical participants: no variance


# ---------------------------------------------------------------------------
# Configurable heads (extended bias set)
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch")


class TestConfigurableHeads:
    def test_extended_head_shapes(self):
        from biasformer.bias_heads import BiasHead
        head = BiasHead(hidden_dim=8, bias_names=EXTENDED_BIAS_NAMES)
        out = head(torch.randn(3, 8))
        assert out.cls_logits.shape == (3, 6) and out.int_logits.shape == (3, 6, 4)
        assert head.predict(torch.randn(2, 8))["bias_names"] == EXTENDED_BIAS_NAMES
        assert head.config()["bias_names"] == EXTENDED_BIAS_NAMES

    def test_invalid_configs(self):
        from biasformer.bias_heads import BiasHead
        with pytest.raises(ValueError):
            BiasHead(8, n_biases=3, bias_names=["a", "b"])
        with pytest.raises(ValueError):
            BiasHead(8, bias_names=["a", "a"])
        with pytest.raises(ValueError):
            BiasHead(8, bias_names=["a", "b"], pos_weight=torch.ones(3))

    def test_default_is_original_four(self):
        from biasformer.bias_heads import BiasHead
        assert BiasHead(8).bias_names == ["anchoring", "framing", "confirmation", "overconfidence"]
        assert BiasHead(8, n_biases=1).bias_names == ["anchoring"]

    def test_partially_labeled_extended_training_and_checkpoint(self, tmp_path):
        from biasformer.training import TrainConfig, fit, load_checkpoint, predict_arrays, save_checkpoint
        rng = np.random.default_rng(0)
        n, d = 90, 6
        X = rng.normal(size=(n, d)).astype(np.float32)
        yc = np.full((n, 6), NAN)
        yi = np.full((n, 6), NAN)
        # rows 0-44 labeled only for optimism (col 4), rows 45-89 only for conjunction (col 5)
        yc[:45, 4] = (X[:45, 0] > 0).astype(float)
        yi[:45, 4] = np.where(X[:45, 0] > 0, 2.0, 0.0)
        yc[45:, 5] = (X[45:, 1] > 0).astype(float)
        yi[45:, 5] = np.where(X[45:, 1] > 0, 3.0, 0.0)
        cfg = TrainConfig(seed=0, max_epochs=5, bias_names=EXTENDED_BIAS_NAMES)
        idx = rng.permutation(n)
        tr, va = idx[:70], idx[70:]
        model, hist = fit(X[tr], yc[tr], yi[tr], X[va], yc[va], yi[va], cfg)
        assert all(np.isfinite(h["train_total_loss"]) for h in hist)
        save_checkpoint(model, cfg, tmp_path / "m.pt")
        loaded, ckpt = load_checkpoint(tmp_path / "m.pt")
        assert loaded.head.bias_names == EXTENDED_BIAS_NAMES
        np.testing.assert_allclose(predict_arrays(model, torch.as_tensor(X))["cls_probs"],
                                   predict_arrays(loaded, torch.as_tensor(X))["cls_probs"], rtol=1e-6)

    def test_bias_names_must_match_label_columns(self):
        from biasformer.training import TrainConfig, fit
        X = np.zeros((10, 3), dtype=np.float32)
        y = np.full((10, 2), NAN)
        with pytest.raises(ValueError):
            fit(X, y, y, X, y, y, TrainConfig(max_epochs=1, bias_names=["a", "b", "c"]))
