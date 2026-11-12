"""
biasformer.bias_registry
========================
Single source of truth for the Person 4 bias library: which biases exist,
their evidential status, measurement, 0-4 intensity definition, the fields
that must never be model inputs, and the candidate feasibility matrix.

Status values (``status``: the strongest REAL-data evidence for the bias)
------------------------------------------------------------------------
``real``        participant-level labels are produced from real Psych-101
                data and validated
``synthetic``   operationalization implemented and unit-tested, but no
                Psych-101 experiment provides the required design
``population``  population-level analysis, which may be exploratory or
                inconclusive; no released participant-level labels
``unsupported`` no suitable real-data design; a separate synthetic demo
                may still exist
``rejected``    not implemented (see feasibility matrix)

Three further fields keep the levels of evidence apart:

``real_data_level``  ``individual`` | ``population_only`` | ``unsupported``
``training_status``  what predictive training on REAL labels exists - never
                     "trained" unless a real-data run produced metrics; a
                     placeholder-encoder baseline is labelled as such
``synthetic_module`` the synthetic-demo operationalization that remains in
                     ``bias_labels`` (its thresholds are ``thresholds`` only
                     when the bias has no real participant-level measure)

Common meaning of the 0-4 intensity scale
-----------------------------------------
For every bias the scale is an ORDINAL grading of the size of the
participant's measured deviation in the bias direction, on that bias's own
measurement scale:

    0  none        no deviation in the bias direction (includes the opposite
                   direction, e.g. underconfidence or pessimistic learning)
    1  weak        smallest resolvable deviation; within plausible noise
    2  moderate    clearly present
    3  strong      large
    4  very strong extreme for this measure

Cut points are fixed a priori per bias (never fitted to data).  Levels are
NOT comparable in absolute magnitude across biases (a level-3 overconfidence
and a level-3 optimism are different quantities), so metrics are always
reported per bias.  Intensity is a property of the participant's behaviour,
not the model's prediction confidence (that is ``cls_probs``).
Binary label = 1  ⇔  intensity ≥ 1.  Unassessable = NaN in both.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from biasformer.bias_intensity import (
    ANCHORING_THRESHOLDS,
    CONFIRMATION_LEARNING_THRESHOLDS,
    CONJUNCTION_THRESHOLDS,
    FRAMING_THRESHOLDS,
    OPTIMISM_THRESHOLDS,
    OVERCONFIDENCE_THRESHOLDS,
    RECENCY_THRESHOLDS,
)

LEVEL_NAMES = ("none", "weak", "moderate", "strong", "very strong")
VALID_STATUSES = frozenset({"real", "synthetic", "population", "unsupported", "rejected"})


@dataclass(frozen=True)
class BiasSpec:
    name: str
    status: str
    construct: str
    experiments: tuple[str, ...]
    unit: str
    measurement: str
    label_rule: str
    thresholds: tuple[float, float, float, float]
    level_meaning: tuple[str, str, str, str, str]
    forbidden_inputs: tuple[str, ...]
    module: str
    reliability: str
    references: tuple[str, ...] = field(default_factory=tuple)
    real_data_level: str = "unsupported"
    training_status: str = "not_trained"
    synthetic_module: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Unknown bias status: {self.status!r}")

    def to_dict(self) -> dict:
        return asdict(self)


REGISTRY: dict[str, BiasSpec] = {
    "anchoring": BiasSpec(
        name="anchoring", status="population",
        construct="Exploratory population-level association with preceding unrelated judgments; incidental anchoring is not statistically established",
        experiments=("zhu2020bayesian/exp1.csv", "zhu2020bayesian/exp2.csv"), unit="population (participant × query)",
        measurement="Within-query fixed-effects lag-1 association slope, controlling position; participant-level bootstrap; inconclusive lag-2 placebo comparison (difference 0.0145, 95% CI [-0.0127, 0.0426], p=0.156)",
        label_rule="No individual labels released unless split-half Spearman-Brown ≥ 0.5 and individual mapping is validated",
        thresholds=ANCHORING_THRESHOLDS,
        level_meaning=("<5 % of anchor distance", "5–20 %", "20–40 %", "40–60 %", "≥60 % of the way to the anchor"),
        forbidden_inputs=("all probability judgments and their sequence", "anchoring_slope_lag1", "anchoring_slope_lag2",
                          "anchor_value", "neutral_value", "decision_value"),
        module="biasformer.psych101_anchoring",
        reliability="Split-half Spearman-Brown -0.0440 < 0.5 release threshold; no individual labels",
        real_data_level="population_only",
        synthetic_module="biasformer.bias_labels.label_anchoring",
        references=("Zhu, Sanborn & Chater 2020", "Epley & Gilovich 2001", "Critcher & Gilovich 2008"),
    ),
    "framing": BiasSpec(
        name="framing", status="unsupported",
        construct="Choices differ between equivalent gain/loss descriptions",
        experiments=(), unit="participant (≥5 trials per frame)",
        measurement="|P(risky│gain) − P(risky│loss)|",
        label_rule="1 if effect ≥ 0.10",
        thresholds=FRAMING_THRESHOLDS,
        level_meaning=("<5 pp", "5–15 pp", "15–30 pp", "30–50 pp", "≥50 pp difference in risky choice"),
        forbidden_inputs=("frame_condition", "risky_choice"),
        module="",
        synthetic_module="biasformer.bias_labels.label_framing",
        real_data_level="unsupported",
        reliability="No suitable equivalent-outcome gain/loss design in real Psych-101 data",
        references=("Tversky & Kahneman 1981", "Kühberger 1998"),
    ),
    "confirmation": BiasSpec(
        name="confirmation", status="real",
        construct="Confirmatory versus disconfirmatory learning-rate asymmetry under complete feedback; choice perseveration modelled separately",
        experiments=tuple(f"garcia2023experiential/exp{i}.csv" for i in (1, 2, 3, 4)) + ("plonsky2018when/exp1.csv",),
        unit="assessable participant (feedback trials only)",
        measurement="A = (alpha_CON - alpha_DIS)/(alpha_CON + alpha_DIS), participant MAP RL fit with separate kappa perseveration",
        label_rule="1 if A > 0; NaN on parse issues, <40 feedback trials, nonfinite A, or no learning signal (ML LR p ≥ .05)",
        thresholds=CONFIRMATION_LEARNING_THRESHOLDS,
        level_meaning=("A < 1e-9 (symmetric, disconfirmatory or below numerical floor)",
                       "1e-9 ≤ A < 0.10", "0.10 ≤ A < 0.30", "0.30 ≤ A < 0.60", "A ≥ 0.60 (alpha_CON/alpha_DIS ≥ 4)"),
        forbidden_inputs=("feedback-phase choices and outcomes", "alpha_con", "alpha_dis", "beta", "kappa", "asymmetry", "lr_p", "nll_ml", "nll_no_learning"),
        module="biasformer.psych101_confirmation",
        reliability="Model-dependent labels; LR assessability, parameter recovery and four-rate confirmation-versus-positivity checks in three_bias_analysis.json",
        references=("Palminteri et al. 2017", "Lefebvre et al. 2022"),
        real_data_level="individual",
        training_status="not_trained",
        synthetic_module="biasformer.bias_labels.label_confirmation",
    ),
    "overconfidence": BiasSpec(
        name="overconfidence", status="real",
        construct="Overestimation of own performance (Moore & Healy 2008)",
        experiments=("jansen2021dunningkruger/exp1.csv",), unit="participant",
        measurement="(post-test estimated # correct − actual # correct) / 20; actual from official OSF answer key",
        label_rule="1 if gap > 0",
        thresholds=OVERCONFIDENCE_THRESHOLDS,
        level_meaning=("accurate or underconfident", "1 item over", "2–3 items over", "4–6 items over", "≥7 of 20 items over"),
        forbidden_inputs=("abs_pre", "rel_pre", "diff_other_pre", "diff_self_pre", "abs_post", "rel_post",
                          "diff_other_post", "diff_self_post", "actual_score", "actual_percentile",
                          "overconfidence_gap_raw", "overestimation_pre_raw", "overplacement_post_raw", "n_answered"),
        module="biasformer.psych101_overconfidence",
        real_data_level="individual",
        reliability="score reproduces authors' SC0 3,515/3,515; DK pattern reproduced (r(score, gap) = −0.52)",
        references=("Jansen, Rafferty & Griffiths 2021", "Moore & Healy 2008", "Kruger & Dunning 1999"),
    ),
    "optimism": BiasSpec(
        name="optimism", status="real",
        construct="Optimistic (valence-asymmetric) reinforcement learning: α+ > α−",
        experiments=("lefebvre2017behavioural/exp1.csv", "lefebvre2017behavioural/exp2.csv"), unit="participant",
        measurement="A = (α+ − α−)/(α+ + α−) from per-participant MLE of an RL model with choice perseveration",
        label_rule="1 if A > 0; unassessable if learning model does not beat stickiness-only model (LR test p ≥ .05)",
        thresholds=OPTIMISM_THRESHOLDS,
        level_meaning=("α+ ≤ α− (symmetric or pessimistic)", "α+/α− up to 1.22", "1.22–1.86", "1.86–4", "α+ ≥ 4 × α−"),
        forbidden_inputs=("alpha_pos", "alpha_neg", "beta", "kappa", "asymmetry", "nll", "nll_null", "lr_stat", "lr_p"),
        module="biasformer.psych101_asymmetric_learning",
        real_data_level="individual",
        reliability="parameter recovery (see reports/person4/expanded_bias_methodology.md)",
        references=("Lefebvre et al. 2017", "Palminteri & Lebreton 2022", "Katahira 2018", "Sugawara & Katahira 2021"),
    ),
    "conjunction_fallacy": BiasSpec(
        name="conjunction_fallacy", status="real",
        construct="Probability judgments violate the extension rule (conjunction/disjunction fallacy); "
                  "behavioural signature associated with the representativeness heuristic",
        experiments=("zhu2020bayesian/exp1.csv", "zhu2020bayesian/exp2.csv"), unit="participant",
        measurement="mean over tests of P̂(X∧Y) − min(P̂(X),P̂(Y)) and max(P̂(X),P̂(Y)) − P̂(X∨Y) (3-repetition means)",
        label_rule="1 if mean excess > 0",
        thresholds=CONJUNCTION_THRESHOLDS,
        level_meaning=("coherent on average", "<5 pp mean excess", "5–10 pp", "10–20 pp", "≥20 pp mean excess"),
        forbidden_inputs=("all probability estimates of the participant (the label is a function of them)",),
        module="biasformer.psych101_conjunction",
        real_data_level="individual",
        reliability="repetition reliability (see expanded_bias_methodology.md)",
        references=("Tversky & Kahneman 1983", "Zhu, Sanborn & Chater 2020", "Costello & Watts 2014"),
    ),
    "recency": BiasSpec(
        name="recency", status="population",
        construct="Later samples weigh more than earlier samples in decisions from experience",
        experiments=("wulff2018sampling/exp1.csv",), unit="population (problems pooled)",
        measurement="P(choice follows second-half sample means │ halves disagree)",
        label_rule="no participant labels released (split-half reliability too low)",
        thresholds=RECENCY_THRESHOLDS,
        level_meaning=("—", "—", "—", "—", "—"),
        forbidden_inputs=("final choices of discordant problems",),
        module="biasformer.psych101_recency",
        real_data_level="population_only",
        reliability="split-half Spearman-Brown 0.10–0.33 → insufficient for individual labels",
        references=("Hertwig, Barron, Weber & Erev 2004", "Wulff et al. 2018"),
    ),
}

#: Bias outputs a BiasHead should expose when trained on the real labels.
#: The first four keep their original order for backward compatibility.
EXTENDED_BIAS_NAMES: list[str] = ["anchoring", "framing", "confirmation", "overconfidence",
                                  "optimism", "conjunction_fallacy"]
#: Biases whose real labels are built by ``build_expanded_bias_dataset.py`` and
#: trained/evaluated by ``train_real_bias.py``.  Confirmation has real labels too
#: but its own pipeline (``build_three_bias_dataset.py`` / ``train_three_bias.py``),
#: so it is listed in ``REAL_LABEL_BIASES`` only.
THREE_BIAS_PIPELINE: tuple[str, ...] = ("confirmation",)
REAL_DATA_BIASES: list[str] = [b for b, s in REGISTRY.items()
                               if s.status == "real" and b not in THREE_BIAS_PIPELINE]
#: Every bias with released participant-level labels from real data.
REAL_LABEL_BIASES: list[str] = [b for b, s in REGISTRY.items() if s.real_data_level == "individual"]
#: Biases analysed at population level, including inconclusive associations.
POPULATION_ONLY_BIASES: list[str] = [b for b, s in REGISTRY.items() if s.real_data_level == "population_only"]


def intensity_documentation() -> list[dict]:
    """Rows (bias, level, level name, condition, behavioural meaning)."""
    rows = []
    for b, s in REGISTRY.items():
        if b not in EXTENDED_BIAS_NAMES:  # no model output (e.g. recency)
            continue
        t = s.thresholds
        conds = (f"value < {t[0]:g}", f"{t[0]:g} ≤ value < {t[1]:g}", f"{t[1]:g} ≤ value < {t[2]:g}",
                 f"{t[2]:g} ≤ value < {t[3]:g}", f"value ≥ {t[3]:g}")
        source = "real" if s.real_data_level == "individual" else "synthetic"
        for lvl in range(5):
            rows.append({"bias": b, "status": s.status, "intensity_source": source, "level": lvl,
                         "level_name": LEVEL_NAMES[lvl], "condition": conds[lvl],
                         "behavioural_meaning": s.level_meaning[lvl]})
    return rows


# ---------------------------------------------------------------------------
# Feasibility matrix (evidence gathered in reports/person4/*.md; every row
# was checked against Psych-101 prompts_training.jsonl transcripts)
# ---------------------------------------------------------------------------

_F = "bias,suitable_experiments,required_evidence,available_evidence,labeling_feasibility,intensity_feasibility,confidence,decision,reason"

FEASIBILITY: list[dict[str, str]] = [
    dict(bias="overconfidence", suitable_experiments="jansen2021dunningkruger/exp1.csv",
         required_evidence="self-assessed performance + objective accuracy for the same task",
         available_evidence="pre/post estimated score and percentile in transcript; correctness from official OSF answer key (validated 3,515/3,515)",
         labeling_feasibility="yes (participant)", intensity_feasibility="yes (0-4 from gap, 1/20 resolution)",
         confidence="high", decision="implemented (real)",
         reason="Direct overestimation measure; reproduces published Dunning-Kruger pattern"),
    dict(bias="optimism bias", suitable_experiments="lefebvre2017behavioural/exp1.csv; exp2.csv",
         required_evidence="trial-by-trial choices + received outcomes in a learning task",
         available_evidence="96 trials/participant, chosen outcome shown (partial feedback); 77 participants",
         labeling_feasibility="yes (model-based, participant)", intensity_feasibility="yes (learning-rate asymmetry)",
         confidence="moderate", decision="implemented (real)",
         reason="Original paper's own construct; perseveration controlled; parameter recovery checked; small N, model-dependent"),
    dict(bias="negativity bias", suitable_experiments="lefebvre2017behavioural/exp1.csv; exp2.csv",
         required_evidence="as optimism bias (α− > α+)",
         available_evidence="same fits as optimism bias",
         labeling_feasibility="yes but redundant", intensity_feasibility="yes (negative asymmetry)",
         confidence="moderate", decision="not a separate output",
         reason="Opposite pole of the same parameter; a separate head would be the complement of optimism. Signed asymmetry is stored"),
    dict(bias="representativeness heuristic (conjunction/disjunction fallacy)", suitable_experiments="zhu2020bayesian/exp1.csv; exp2.csv",
         required_evidence="probability judgments for events and their conjunctions/disjunctions by the same person",
         available_evidence="marginals, negations, conjunctions, disjunctions, conditionals; each asked 3 times; 128 participants",
         labeling_feasibility="yes (participant)", intensity_feasibility="yes (mean extension-rule excess)",
         confidence="moderate", decision="implemented (real) as conjunction_fallacy",
         reason="Normative violation is objective; mechanism (representativeness vs noisy sampling) not identifiable with weather events"),
    dict(bias="recency bias", suitable_experiments="wulff2018sampling/exp1.csv",
         required_evidence="ordered outcome samples + subsequent choice",
         available_evidence="37,357 sampling problems, 3,942 participants; 12,056 discordant problems",
         labeling_feasibility="population only", intensity_feasibility="no (participant level unreliable)",
         confidence="high for population effect; low for individuals", decision="population-level analysis only",
         reason="Effect is robust across problems but participant split-half reliability is 0.10-0.33"),
    dict(bias="anchoring", suitable_experiments="zhu2020bayesian/exp1.csv; zhu2020bayesian/exp2.csv",
         required_evidence="repeated judgments with randomised query order and preceding unrelated responses",
         available_evidence="128 participants (55 + 73), 19740 responses, 10659 unrelated lag-1 FE transitions; lag-1 slope 0.0348, lag-2 0.0202; 1000 participant-level resamples; Spearman-Brown -0.0440 < 0.5; see three_bias_analysis.json for CIs",
         labeling_feasibility="population only; individual release requires Spearman-Brown ≥ 0.5",
         intensity_feasibility="no released individual intensity; synthetic scale retained", confidence="exploratory association; inconclusive placebo comparison; individual reliability insufficient",
         decision="exploratory population-level association only",
         reason="Incidental anchoring is not statistically established; lag1-minus-lag2 difference 0.0145, 95% CI [-0.0127, 0.0426] includes zero (bootstrap p=0.156); no individual labels; predictive model not trained"),
    dict(bias="framing effect", suitable_experiments="none",
         required_evidence="objectively equivalent options under gain vs loss descriptions",
         available_evidence="gain/loss domains differ objectively; ruggeri2022 frame-like items are 100% one-sided artifacts",
         labeling_feasibility="no", intensity_feasibility="no", confidence="high",
         decision="unsupported (real data); separate synthetic demo retained", reason="No equivalent-outcome frames"),
    dict(bias="confirmation bias", suitable_experiments="; ".join(REGISTRY["confirmation"].experiments),
         required_evidence="repeated choices with chosen and forgone outcomes (complete feedback)",
         available_evidence="462/562 assessable; garcia2023experiential/exp1.csv: 60/87 assessable (55 positive, 5 negative); garcia2023experiential/exp2.csv: 73/87 assessable (56 positive, 17 negative); garcia2023experiential/exp3.csv: 79/86 assessable (71 positive, 8 negative); garcia2023experiential/exp4.csv: 71/86 assessable (58 positive, 13 negative); plonsky2018when/exp1.csv: 179/216 assessable (158 positive, 21 negative); feedback-only MAP RL; see three_bias_analysis.json for recovery and four-rate checks",
         labeling_feasibility="participant labels only when parsing succeeds, ≥40 feedback trials and LR p < .05",
         intensity_feasibility="yes for assessable participants: normalized alpha_CON versus alpha_DIS; cut points 1e-9/0.10/0.30/0.60",
         confidence="model-dependent; recovery r=0.763, label agreement 89.4%, intensity agreement 60.8%; both families confirmatory in four-rate check",
         decision="implemented (real participant labels)",
         reason="Confirmatory learning, not ordinary choice perseveration (separate kappa); limited model identifiability; predictive model not trained"),
    dict(bias="loss aversion", suitable_experiments="peterson2021using; plonsky2018when (mixed gambles)",
         required_evidence="many mixed gain/loss gambles vs a sure reference with varied gain/loss ratios, to separate λ from curvature and probability weighting",
         available_evidence="choices13k: median 12 mixed options across ~17 heterogeneous problems per participant; no sure-zero accept/reject design",
         labeling_feasibility="not at participant level", intensity_feasibility="no", confidence="moderate",
         decision="rejected (future: population-level prospect-theory fit, Person 5)",
         reason="λ not identifiable per participant from heterogeneous problems"),
    dict(bias="ambiguity aversion", suitable_experiments="peterson2021using; plonsky2018when ('unknown chance')",
         required_evidence="choice between ambiguous and matched known-probability option, repeated per participant",
         available_evidence="median 3 (choices13k) / 7 (CPC18) ambiguous options per participant; no matched known-probability counterpart",
         labeling_feasibility="not at participant level", intensity_feasibility="no", confidence="moderate",
         decision="rejected", reason="No within-participant control condition"),
    dict(bias="status quo bias", suitable_experiments="none",
         required_evidence="a default/status-quo option manipulated across conditions",
         available_evidence="no default manipulation; choice perseveration exists (modelled as κ) but is not status quo bias",
         labeling_feasibility="no", intensity_feasibility="no", confidence="high", decision="rejected", reason="No design"),
    dict(bias="sunk cost fallacy", suitable_experiments="none",
         required_evidence="prior unrecoverable investment manipulated, continuation decision",
         available_evidence="none (BART/CCT losses are not sunk-cost manipulations)",
         labeling_feasibility="no", intensity_feasibility="no", confidence="high", decision="rejected", reason="No design"),
    dict(bias="hindsight bias", suitable_experiments="none",
         required_evidence="judgment before outcome + recalled/re-judged after outcome knowledge",
         available_evidence="no recall-of-prior-judgment design",
         labeling_feasibility="no", intensity_feasibility="no", confidence="high", decision="rejected", reason="No design"),
    dict(bias="availability heuristic", suitable_experiments="none",
         required_evidence="frequency judgments manipulated by ease of retrieval",
         available_evidence="memory tasks (cox2017, popov2023) have no frequency-judgment manipulation",
         labeling_feasibility="no", intensity_feasibility="no", confidence="high", decision="rejected", reason="No design"),
    dict(bias="bandwagon effect", suitable_experiments="none",
         required_evidence="information about others' choices manipulated",
         available_evidence="no social information in any experiment",
         labeling_feasibility="no", intensity_feasibility="no", confidence="high", decision="rejected", reason="No design"),
    dict(bias="base-rate neglect", suitable_experiments="none",
         required_evidence="posterior judgments with explicit base rates and diagnostic evidence",
         available_evidence="zhu2020 has conditional probabilities but no base-rate/likelihood problems",
         labeling_feasibility="no", intensity_feasibility="no", confidence="moderate", decision="rejected",
         reason="Conditional-probability coherence is a different construct"),
    dict(bias="endowment effect", suitable_experiments="none",
         required_evidence="ownership manipulation; WTA vs WTP",
         available_evidence="none", labeling_feasibility="no", intensity_feasibility="no",
         confidence="high", decision="rejected", reason="No design"),
    dict(bias="planning fallacy", suitable_experiments="none",
         required_evidence="predicted vs actual task completion time",
         available_evidence="none", labeling_feasibility="no", intensity_feasibility="no",
         confidence="high", decision="rejected", reason="No design"),
    dict(bias="choice-supportive bias", suitable_experiments="garcia2023experiential (part 3 odds estimates) - candidate",
         required_evidence="post-choice evaluations of chosen vs unchosen options with known true values and equal exposure",
         available_evidence="odds estimates exist, but true experiential probabilities are not in the transcript and chosen options are sampled more (exposure confound)",
         labeling_feasibility="no", intensity_feasibility="no", confidence="moderate", decision="rejected (future work)",
         reason="Needs design key and exposure control"),
]


def feasibility_rows() -> list[dict[str, str]]:
    return [dict(r) for r in FEASIBILITY]


FEASIBILITY_COLUMNS = _F.split(",")
