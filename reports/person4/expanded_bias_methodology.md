# Expanded cognitive-bias methodology (Person 4)

**Scope.** The question was which cognitive biases, beyond the original
four, can be measured from real human sequential decision data in Psych-101,
and how. The original expanded-bias numbers come from `scripts/build_expanded_bias_dataset.py` run
on 2026-11-12 on the full, SHA-256-verified `prompts_training.jsonl` (76
experiment files). Machine-readable results are in
`expanded_bias_analysis.json`, and the candidate decisions are in
`bias_feasibility_matrix.csv`. Updated anchoring and confirmation observations
in the outcome table come from `three_bias_analysis.json`; the anchoring
placebo comparison is inconclusive and no individual anchoring labels exist.

## 1. Selection procedure

For each candidate bias:
1. **Search for a design** in the 76 experiment files. We used a keyword
   screen (`psych101_experiment_audit.csv`), the Centaur task list, and
   manual reading of transcripts.
2. **Write down the required design:** the manipulation or comparison
   condition, and the observable behaviour.
3. **Check that the transcript actually contains that evidence,** with
   counts per participant.
4. **Measure reliability before releasing labels.** We used split-half,
   test–retest across repetitions, or parameter recovery, depending on the
   bias.
5. **Decide:**
   - *real* means participant-level labels are released;
   - *population* means analysis is limited to the population level; exploratory associations and inconclusive comparisons are identified explicitly;
   - *unsupported* means no suitable real-data design was found; a separate synthetic demo may exist;
   - *synthetic* remains available for synthetic-only operationalizations;
   - *rejected* means not implemented.

A bias is only released as a model target when its labels are both
**valid** (the design supports the construct) and **reliable** enough at the
participant level.

## 2. Outcome

| Bias | Decision | Experiments | Participants labeled | Reliability evidence |
|---|---|---|---|---|
| Overconfidence (existing) | **real** | jansen2021dunningkruger | 3,192 | Official key reproduces the authors' scores 3,515/3,515; Dunning–Kruger pattern reproduced |
| **Optimism bias** (new) | **real** | lefebvre2017behavioural exp1+exp2 | 65 of 77 (12 unassessable) | Parameter recovery: asymmetry r = 0.86, label agreement 83 % |
| **Conjunction/disjunction fallacy** (new; representativeness signature) | **real** | zhu2020bayesian exp1+exp2 | 128 | Repetition reliability: mean inter-repetition r = 0.61, Spearman-Brown 0.82 |
| **Recency** (new) | **population only** | wulff2018sampling | – | Population effect is robust, but participant split-half reliability is only 0.10–0.33 |
| Anchoring | exploratory population-level association; inconclusive placebo comparison | zhu2020bayesian exp1+2 | 0 | lag1-minus-lag2 = 0.0145, 95% CI [-0.0127, 0.0426], bootstrap p=0.156; individual reliability -0.044 < 0.5 |
| Framing | unsupported (real data); separate synthetic demo retained | none | 0 | No equivalent gain/loss conditions identified |
| Confirmation | real participant labels; predictive training not run | garcia2023experiential exp1-4; plonsky2018when exp1 | 462 of 562 | Complete-feedback learning-rate asymmetry; separate kappa perseveration parameter |
| Loss aversion, ambiguity aversion, status quo, sunk cost, hindsight, availability, bandwagon, base-rate neglect, endowment, planning fallacy, choice-supportive | rejected | – | 0 | See §6 and the feasibility matrix |
| Negativity bias | not a separate output | lefebvre2017 | (same fits) | It is the opposite pole of the optimism measurement |

## 3. Optimism bias: valence-asymmetric reinforcement learning

**Source.** Lefebvre, Lebreton, Meyniel, Bourgeois-Gironde & Palminteri
(2017), *Nature Human Behaviour* 1:0067. Optimistic learning was that
paper's own construct, defined as learning more from positive than from
negative prediction errors.

**Design in the transcripts.**
- Four casinos, each a fixed pair of slot machines. Participants visit
  each casino 24 times, for 96 trials.
- Only the outcome of the chosen machine is shown.
- Outcomes are {0, 0.5} in exp1 and {−0.5, +0.5} in exp2.
- There are 44 participants in exp1 and 33 in exp2.

**Model.** One fit per participant, by maximum likelihood with 12
L-BFGS-B starts:
- Rewards are rescaled to {0, 1} (exp1) or {−1, 1} (exp2).
- Q-values start at the outcome midpoint.
- Q is updated with learning rate α+ after a positive prediction error and
  α− after a negative one.
- Choice probability is σ(β(Q_a − Q_b) + κ·stick), where *stick* is ±1
  depending on the previous choice in that casino.
- Bounds: α± ∈ [0, 1], β ∈ [0, 30], κ ∈ [−5, 5].

**Perseveration is controlled on purpose.** Leaving κ out is known to
create spurious α+ > α− (Katahira 2018; Sugawara & Katahira 2021). Our own
sensitivity analysis confirms this on these data:

| Model | Participants with A > 0 | Median A |
|---|---|---|
| with κ (used for labels) | 75.4 % | 0.29 |
| without κ | 92.3 % | 0.59 |

**Label.** The asymmetry is A = (α+ − α−)/(α+ + α−).
- Label = 1 if A > 0, and 0 if A ≤ 0.
- The label is **unassessable** when the learning model does not beat a
  learning-free, stickiness-only model (likelihood-ratio test, df = 3,
  p ≥ .05). This applies to 12 of 77 participants: without a learning
  signal, α± cannot be identified.

**Intensity (fixed a priori).** The cut points on A are 0, 0.10, 0.30 and
0.60, which correspond to α+/α− ratios of 1, 1.22, 1.86 and 4.

**Results.**
- 65 participants are assessable: 49 optimistic and 16 not (15 of those
  have A < 0, i.e. pessimistic).
- Intensity counts for levels 0/1/2/3/4: exp1 10/1/8/3/14, exp2 6/2/6/4/11.
- Medians among assessable participants: α+ = 0.17, α− = 0.07, β = 7.3,
  κ = 0.43. This replicates the paper's α+ > α− at group level.

**Parameter recovery.** Each assessable participant was simulated on their
own casino sequence, using their fitted parameters and their observed
per-machine win frequencies, and then refitted:
- 65/65 simulations were recovered as learning;
- asymmetry Pearson r = 0.86 (Spearman 0.84);
- binary-label agreement 83 %;
- exact intensity agreement 68 %.

**Limitations**
- The label depends on the model; a different model family could
  reclassify some participants.
- Boundary estimates are common: 25 of 65 have β at its bound of 30, and
  10 of 65 have α− ≈ 0, which gives A = 1. As a result, level 4 is partly
  produced by maximum-likelihood boundary solutions. A hierarchical or MAP
  fit would shrink these extremes; that is future work.
- Recovery uses the participant's observed win frequencies, because the
  true reward probabilities are not in the transcript.
- N = 77 is small.
- Optimism here is a *learning* asymmetry. It is not the belief-based
  "optimism bias" of Sharot (2011), which needs belief-updating designs.

## 4. Conjunction/disjunction fallacy (representativeness signature)

**Source.** Zhu, Sanborn & Chater (2020), *Psychological Review* 127:719.
Tversky & Kahneman (1983) introduced the conjunction fallacy as the
signature of the representativeness heuristic.

**Design in the transcripts.**
- Participants estimate probabilities (0–100 %) of weather events in
  England for 2 event pairs (exp1, 40 queries) or 3 pairs (exp2, 60
  queries).
- The queries cover A, B, their negations, all conjunctions and
  disjunctions of the literals, and conditionals.
- **Every query is asked three times.**

**Measurement.** The extension rule must hold for any coherent judge:
P(X∧Y) ≤ min(P(X), P(Y)) and P(X∨Y) ≥ max(P(X), P(Y)).
- For each conjunction and disjunction query whose two components were
  also judged, the **excess** is the amount by which the bound is violated,
  in probability units (positive = violation).
- Each estimate is the mean of its three repetitions.
- This gives 16 tests per participant in exp1 and 24 in exp2.
- The participant's measurement is the mean excess over all their tests.

**Why the mean, not "any violation".** All 128 participants violate the
rule at least once (mean violation rate 0.59), because independent
response noise alone produces isolated violations (Costello & Watts 2014).
A label of "any violation" would be positive for everyone, so it carries no
information. The mean excess instead asks whether the participant violates
the rule *on average*.

**Label and intensity.**
- Label = 1 if mean excess > 0.
- Intensity cut points are 0, 5, 10 and 20 percentage points, fixed a
  priori.
- Unassessable if the participant has fewer than 8 tests or any estimate is
  invalid. This happened to 0 of 128.

**Results.**
- 117 positive and 11 negative.
- Intensity counts for levels 0/1/2/3/4: exp1 7/6/20/19/3, exp2 4/18/31/20/0.
- Mean excess is 0.078. Disjunction excess (0.120) is larger than
  conjunction excess (0.037).

**Reliability.** The mean inter-repetition correlation of the measurement
is 0.61, and the Spearman-Brown reliability of the three-repetition mean is
0.82.

**Limitations**
- The mechanism is not identified. With weather events, which have no
  representativeness-inducing descriptions, the violations are equally
  consistent with noisy probabilistic sampling (Zhu et al.'s Bayesian
  sampler). The bias is therefore named after the behaviour,
  *conjunction_fallacy*, and not after the heuristic.
- The classes are very imbalanced: 91 % positive.
- N = 128.

## 5. Recency in decisions from experience: population level only

**Source.** Wulff, Mergenthaler-Canseco & Hertwig (2018) meta-analytic
data; the method follows Hertwig, Barron, Weber & Erev (2004).

**Design.** Participants freely sample two lotteries and then make one
consequential choice. The data contain 37,357 problems from 3,942
participants, and every problem parses (two final-choice wordings are
handled). 5,249 problems are unusable (ties within a half, or fewer than 2
samples of an option).

**Measure.** Each option's samples are split into a first half and a
second half. A problem is **discordant** when the halves favour different
options. In a discordant problem, the choice either follows the late
samples or the early ones.

**Population result.**
- 12,056 discordant problems, of which 7,028 follow the late samples:
  **P = 0.583** (95 % CI 0.574–0.592, binomial p ≈ 2×10⁻⁷⁴).
- The analysis pools problems and is not adjusted for clustering within
  participants.

**Why there are no participant labels.** Split-half reliability of the
participant index (odd vs even discordant problems) is too low:

| Minimum discordant problems | Participants | Split-half r | Spearman-Brown |
|---|---|---|---|
| 6 | 557 | 0.05 | 0.10 |
| 8 | 374 | 0.08 | 0.14 |
| 10 | 280 | 0.10 | 0.17 |
| 16 | 144 | 0.19 | 0.33 |

Individual labels would therefore be mostly noise. Releasing them as
training targets would invite models to fit noise. The measurement code and
per-participant indices (`output/real_bias/recency_participants.csv`) are
provided for group-level analysis by Person 5.

**Confounders.**
- Optional stopping: participants choose when to stop sampling, so the
  late samples are endogenous.
- Unequal sample sizes between options.

The result shows that late samples predict choice better than early ones.
It does not isolate memory decay.

## 6. Rejected candidates (details in `bias_feasibility_matrix.csv`)

* **Loss aversion:** choices13k has mixed gambles (median 12 mixed options
  per participant), but spread across about 17 heterogeneous problems, with
  no accept/reject-versus-sure-zero design. λ cannot be separated from value
  curvature and probability weighting for each participant.
  - *Needed:* about 50+ 50/50 mixed gambles per participant with varied
    gain/loss ratios (Tom et al. 2007), or a population-level
    prospect-theory fit (Person 5).
* **Ambiguity aversion:** median 3 ambiguous options per participant in
  choices13k (7 in CPC18), and no matched known-probability version of the
  same problem.
  - *Needed:* Ellsberg-type paired choices.
* **Status quo bias:** no default manipulation. Choice perseveration exists
  and is modelled as κ, but it is not status quo bias.
* **Sunk cost, hindsight, availability, bandwagon, endowment, planning
  fallacy:** the required manipulation (prior investment, pre/post-outcome
  judgment, ease of retrieval, social information, ownership, predicted vs
  actual duration) is absent from every experiment.
* **Base-rate neglect:** no posterior judgments with explicit base rates
  and likelihoods.
* **Choice-supportive bias:** garcia2023 part 3 has odds estimates, but the
  true experiential probabilities are not in the transcript, and chosen
  options are seen more often, which confounds exposure with choice.
* **Negativity bias:** it is measured, as A < 0 (15 of 65 participants),
  but it is the complement of optimism on the same parameter, so a separate
  output would be redundant.

## 7. Intensity scale: consistency across biases

The common semantics are defined in `biasformer/bias_registry.py` and
listed level by level in `intensity_scale_definitions.csv`:

| Level | Common meaning | Overconfidence (gap /20) | Optimism (A) | Conjunction (mean excess) |
|---|---|---|---|---|
| 0 none | no deviation in the bias direction | ≤ 0 | ≤ 0 | ≤ 0 |
| 1 weak | smallest resolvable deviation, within plausible noise | 1 item | ratio ≤ 1.22 | < 5 pp |
| 2 moderate | clearly present | 2–3 items | 1.22–1.86 | 5–10 pp |
| 3 strong | large | 4–6 items | 1.86–4 | 10–20 pp |
| 4 very strong | extreme for this measure | ≥ 7 items | ≥ 4 | ≥ 20 pp |

**Rules that apply to every bias**
- Each bias's cut points are on its own measurement scale and were fixed
  before the data were seen.
- The levels are **ordinal within a bias, not commensurable across
  biases**. All metrics are therefore reported per bias and never averaged
  across biases.
- Intensity describes the participant's behaviour. The model's certainty
  is a different quantity (`cls_probs`).
- Binary label = 1 ⇔ intensity ≥ 1. Not assessable means NaN in both, and
  it is masked out of losses and metrics.

**Where the biases differ**
- Measurement noise sets a different "weak" floor for each bias. A 1-item
  overconfidence, a 5-pp conjunction excess and a small A can all be
  produced by noise.
- Optimism's level 4 is inflated by boundary estimates (§3).
- Conjunction levels are concentrated in 1–3.

These differences are documented here instead of forcing a single
cross-bias scale.

**Losses and metrics**
- Intensity uses the rank-consistent cumulative-link (CORAL) loss with
  per-bias thresholds. Each bias has its own monotone cut points, which
  fits per-bias scales.
- Evaluation uses quadratic-weighted κ, MAE, and exact and within-one
  accuracy, per bias.

## 8. Label table for Person 5

`output/real_bias/bias_labels_all.parquet` holds 3,397 rows (one per
participant) with:
- `bias_<b>` and `bias_<b>_intensity` for the six
  `EXTENDED_BIAS_NAMES`;
- the raw measurements;
- `bias_label_reason` and `bias_label_source`;
- `split`, from Person 1's function applied per experiment.

How missing values should be read:
- A participant whose experiment does not measure a bias has NaN for it,
  meaning "not measured", with no reason entry.
- A participant whose experiment does measure the bias, but whose data were
  inadequate, has NaN with an `unassessable` reason. The 12 Lefebvre
  participants without a learning signal are in this group.
- Both cases are masked identically.

Recreate the table with:
```
python scripts/download_real_data.py
python scripts/build_real_bias_dataset.py
python scripts/build_expanded_bias_dataset.py
```

## References

- Costello & Watts (2014), *Psychological Review* 121.
- Hertwig, Barron, Weber & Erev (2004), *Psychological Science* 15.
- Katahira (2018), *J. Math. Psych.* 87.
- Lefebvre et al. (2017), *Nat. Hum. Behav.* 1:0067.
- Moore & Healy (2008), *Psych. Rev.* 115.
- Palminteri & Lebreton (2022), *Trends Cogn. Sci.* 26.
- Sugawara & Katahira (2021), *Sci. Rep.* 11.
- Tom, Fox, Trepel & Poldrack (2007), *Science* 315.
- Tversky & Kahneman (1983), *Psych. Rev.* 90.
- Wulff, Mergenthaler-Canseco & Hertwig (2018), *Psych. Bull.* 144.
- Zhu, Sanborn & Chater (2020), *Psych. Rev.* 127.
