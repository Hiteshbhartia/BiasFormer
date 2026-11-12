# Bias labeling methodology (Person 4)

> Historical document: its anchoring/confirmation coverage predates `three_bias_analysis.json`. Current evidence is an exploratory population-level anchoring association with an inconclusive placebo comparison (difference 0.0145, 95% CI [-0.0127, 0.0426], p=0.156; no individual labels), unsupported real-data framing with a separate synthetic demo, and 462 assessable confirmation labels with separate kappa perseveration and no predictive training. See `person4_final_implementation_report.md` and `test_run_history.md` for current evidence and test provenance.

## 1. General rules (apply to all biases, real and synthetic)

1. A label is assigned **only** when the experimental design provides the
   evidence the operationalization needs. An unusual choice is never a bias
   label on its own.
2. Not assessable means **`NaN`**, never `0`. A `NaN` is masked out of every
   loss (`MaskedBCEWithLogitsLoss`, `MaskedOrdinalLoss`) and every metric.
   It is never counted as a negative.
3. Every row carries provenance:
   - `bias_label_source`: `operationalized` / `unassessable`;
   - `bias_label_valid`;
   - `bias_assessment_status`;
   - `bias_label_reason`, one `bias:status:reason` entry per bias;
   - for real data, `label_provenance`, which names the external source.
4. Intensity thresholds are fixed **a priori** in
   `biasformer/bias_intensity.py`. They are never fitted to the data, so
   no information flows from validation or test into the targets.
5. Binary labels and intensity are consistent: label = 1 ⇔ intensity ≥ 1.

## 2. Overconfidence (the only bias with real-data labels)

**Experiment:** `jansen2021dunningkruger/exp1.csv` (Psych-101), grammar
test with self-assessment. **Unit:** participant. Each participant gives
one retrospective self-assessment of the whole test.

**Construct:** *overestimation* of one's own performance, following
Moore & Healy (2008, *Psychological Review* 115:502). They separate it from
*overplacement* (relative to others) and *overprecision*.

**Inputs to the label**

| Symbol | Meaning | Source |
|---|---|---|
| E | Post-test estimate of number correct, integer 0–20 | Transcript, `You say <<E>>` after "How many of the 20 grammar questions you just completed do you think you answered correctly?" |
| S | Actual number correct, 0–20 | Transcript answers (option text) scored with the official Qualtrics key (OSF er9ms). Validated to reproduce the authors' `SC0` for 3,515/3,515 OSF rows and 3,192/3,192 linked Psych-101 participants |

**Measurement:** `gap = (E − S) / 20`, in [−1, 1], with steps of 0.05.

**Binary label:** `bias_overconfidence = 1` if `gap > 0`, else `0`.
This is the module-wide default (`overconfidence_threshold = 0`).

**Intensity (0–4)** comes from `overconfidence_gap_to_intensity`. The
thresholds were fixed before the data were seen (Lichtenstein, Fischhoff
& Phillips, 1982):

| Level | Name | Gap | Items over-estimated | Real-data count (n = 3,192) |
|---|---|---|---|---|
| 0 | None | gap ≤ 0 (accurate or under-confident) | ≤ 0 | 1,065 |
| 1 | Weak | 0 < gap < 0.10 | 1 | 318 |
| 2 | Moderate | 0.10 ≤ gap < 0.20 | 2–3 | 654 |
| 3 | Strong | 0.20 ≤ gap < 0.35 | 4–6 | 672 |
| 4 | Very strong | gap ≥ 0.35 | ≥ 7 | 483 |

**Unassessable cases.** These are coded `NaN` with a reason; none occur
in the current data:
- an answer whose text is not among the official options (it is *not*
  scored as wrong, because that would bias the score down);
- fewer than 20 scorable answers;
- a missing estimate, or one that is non-integer or outside 0–20.

**Secondary measures.** These are stored but **not** used as targets:
- `overestimation_pre_raw`: pre-test estimate minus score;
- `overplacement_post_raw`: estimated percentile minus actual percentile,
  where actual percentile = % of the other cohort members with a lower
  score, plus half the ties.

**Validity evidence.** The labels reproduce the Dunning–Kruger pattern:

| Score quartile | Mean score | Mean estimate | Mean gap | % labeled overconfident |
|---|---|---|---|---|
| Q1 (lowest) | 5.79 | 11.26 | +0.273 | 85.0 % |
| Q2 | 9.14 | 11.88 | +0.137 | 73.1 % |
| Q3 | 11.42 | 12.79 | +0.068 | 62.7 % |
| Q4 (highest) | 14.44 | 14.10 | −0.017 | 45.9 % |

**Caveats**
- Overestimation on a single 20-item test includes regression-to-the-mean
  and measurement noise (Jansen et al. 2021 model this explicitly). A
  1-item over-estimate (intensity 1) is within that noise.
- The label describes the participant's self-assessment on *this* test.
  It is not a trait measurement.
- It does not measure overprecision (confidence intervals) or
  item-level calibration, since there are no per-item confidence ratings.

## 3. Biases without real-data labels

Anchoring, framing and confirmation are `NaN` for every real participant;
see `real_dataset_audit.md` §4 for the evidence. The operationalizations in
`biasformer/bias_labels.py` stay available and unit-tested. They are
exercised **only on synthetic data** and are ready if a dataset with the
required design is added:

| Bias | Required design | Measurement (code) | Intensity thresholds |
|---|---|---|---|
| Anchoring | anchor value + matched anchor-free (neutral) estimate | `|D_anchor − D_neutral| / |A − D_neutral|` | 0.05 / 0.20 / 0.40 / 0.60 |
| Framing | objectively equivalent options under gain vs loss frames, binary risky choice, ≥ 5 per frame | `|P(risky│gain) − P(risky│loss)|` | 0.05 / 0.15 / 0.30 / 0.50 |
| Confirmation | prior belief, supporting vs contradicting evidence (≥ 3 each), belief update, optional strength | `mean(update│support) − mean(update│contra)` (strength-normalized) | 0.05 / 0.15 / 0.30 / 0.50 |

## 4. Leakage prevention

**Model inputs** for the real-data baseline are the 20 chosen answer
options only, one-hot encoded (100 dimensions).

**Explicitly excluded**, enforced by `check_no_leakage` in
`scripts/build_real_bias_dataset.py` and checked again before training:
- all 8 self-reports: pre/post score estimates, percentile estimates and
  difficulty ratings (the post estimate is half of the label, and the
  pre-test estimate correlates r = 0.66 with it);
- the score and percentile;
- every `*_raw` measurement;
- every label and intensity column.

**Scoring key:** it comes from the survey file, not from participants'
answers. No information from validation or test participants enters the
label definition. The one exception is the secondary overplacement
measure, whose cohort percentile is defined over all participants; it is
not a training target.

**Splits** come from Person 1's `participant_held_out_split`
(`run_pipeline.py`: 80/10/10 within experiment, seed 42). The result is
2,553 / 319 / 320 participants with no overlap (asserted), and every
participant's rows sit in exactly one split.

## 5. Outputs (`output/real_bias/`, gitignored, regenerate with the scripts)

| File | Content |
|---|---|
| `jansen_overconfidence_participants.parquet/.csv` | One row per participant: ids, split, 8 self-assessments, `answer_q01..q20` (official option index), `actual_score`, measurements, 4 bias labels + 4 intensities, provenance columns, `parse_issues` |
| `jansen_trials.parquet` | One row per participant×question: chosen text, option index, correctness, split |
| `manifest.json` | Input SHA-256s, key validation, OSF cross-check, split parameters, label distributions, feature and excluded columns (copied to `reports/person4/artifacts/real_dataset_manifest.json`) |
