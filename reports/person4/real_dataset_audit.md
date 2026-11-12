# Psych-101 real-dataset audit for cognitive-bias evidence (Person 4)

> Historical document: its anchoring/confirmation coverage predates `three_bias_analysis.json`. Current evidence is an exploratory population-level anchoring association with an inconclusive placebo comparison (difference 0.0145, 95% CI [-0.0127, 0.0426], p=0.156; no individual labels), unsupported real-data framing with a separate synthetic demo, and 462 assessable confirmation labels with separate kappa perseveration and no predictive training. See `person4_final_implementation_report.md` and `test_run_history.md` for current evidence and test provenance.

**Scope:** which Psych-101 experiments can provide defensible labels for
anchoring, framing, confirmation and overconfidence.
**Date:** 2026-11-12. **Status:** completed on the full public dataset.

## 1. Dataset located and verified

| Item | Value |
|---|---|
| Source | Hugging Face `marcelbinz/Psych-101`, file `prompts_training.jsonl` (Apache-2.0) |
| Paper | Binz et al. (2024/2025), *Centaur: a foundation model of human cognition* (arXiv:2410.20268) |
| Size / SHA-256 | 859,179,475 bytes, `7a370a94084acd6f73f20d6559214683cfadcab8a1f69e369df285ba75ccef01` (equals the git-LFS oid published by Hugging Face) |
| Content | 60,092 sessions (one JSON line per participant×experiment), 76 experiment files, 10,681,650 human choices |
| Schema | `text` (natural-language transcript; human responses wrapped in `<< >>`), `experiment`, `participant` (string id) |
| Experiment metadata | Centaur repo `experiments.csv` (task name, task type, split, N) — used to verify task descriptions |

**Incident found during the audit:** the copy that was in `data/psych101/`
at the start was an incomplete download, 329 MB of 859 MB. It held 17,192
complete lines and a truncated last line, so `scripts/audit_psych101.py`
crashed with `JSONDecodeError`. The download was resumed and verified by
SHA-256. `scripts/download_real_data.py` now downloads with resume and
checks the hash. `scripts/build_real_bias_dataset.py` refuses to run on a
file with malformed lines.

**What a transcript contains:** instructions, the trial-by-trial stimuli,
the human choices and any feedback the participant saw. It has no separate
condition columns, no answer keys and no hidden variables. Anything that
was not shown to the participant is absent. Correctness is absent too
unless the task gave feedback.

## 2. Corrections to the repository's experiment descriptions

These were checked against Centaur's `experiments.csv` and the transcripts
themselves, then fixed in `EXPERIMENT_CONDITION_METADATA`:

| Experiment | Previous description (wrong) | Actual task |
|---|---|---|
| `peterson2021using/exp1.csv` | Information integration / Bayesian updating | choices13k: risky choice between two described gambles, some with outcome feedback |
| `frey2017risk/exp1.csv` | Behavioral risk aversion across domains | Balloon Analogue Risk Task (BART) |
| `ruggeri2022globalizability/exp1.csv` | Globalizability of behavioral science findings | Intertemporal choice (temporal discounting) |
| `jansen2021dunningkruger/exp1.csv` | Dunning-Kruger self-assessment | Correct, made specific: grammar test with pre/post self-assessment |

## 3. Screening method

1. **Keyword screen** across all 76 experiment files:
   `scripts/audit_psych101.py` → `psych101_experiment_audit.csv`. It counts
   sessions mentioning confidence, anchor/estimate, framing, gain/loss and
   belief/evidence wording, and stores an instruction excerpt per
   experiment. A keyword hit is **not** evidence; it only selects
   candidates.
2. **Manual inspection** of every flagged experiment's transcripts, plus
   the bias-relevant designs known from the literature (e.g. Lefebvre 2017
   and the choices13k counterfactual feedback).
3. **Original-source check** where the transcript lacks a needed variable
   (Jansen: OSF project er9ms).

Keyword hits that turned out to be false positives:
- `hebart2023things`: "anchor" and "frame" are object names in the odd-one-out task.
- `cox2017information`: "CONFIDENCE" is a study-list *word*, not a rating.
- The many gain/loss hits are payoffs in bandit and gambling tasks, not
  framing manipulations.

## 4. Per-bias findings

### 4.1 Overconfidence: SUPPORTED (one experiment)

**`jansen2021dunningkruger/exp1.csv`** (Jansen, Rafferty & Griffiths, 2021,
*Nature Human Behaviour* 5:756–763): 3,192 participants in the public file.

| Needed evidence | Where it is |
|---|---|
| Stated self-assessment | Transcript: post-test "How many of the 20 grammar questions you just completed do you think you answered correctly? You say <<n>>" (also pre-test version, and percentile estimates) |
| Objective accuracy | **Not in the transcript** (no feedback). Taken from the authors' official answer key: `GradingData` in `Grammar_SA_MTurk_-_attchecks.qsf`, OSF https://osf.io/er9ms |
| Participant answers | Transcript: `Q1..Q20`, five options per question with per-participant shuffled key letters. The choice is resolved to option **text**, then matched to the key |

Verification (all results come from running `scripts/build_real_bias_dataset.py`):

* The official key re-scores the authors' de-identified responses
  (`GrammarData_deidentified.csv`, 3,515 rows) and **matches their Qualtrics
  score `SC0` exactly for 3,515/3,515 participants**.
* All 3,192 Psych-101 transcripts parse without issues (0 parse problems).
* Every Psych-101 participant was linked to an OSF row by an **exact
  28-field fingerprint**: 8 self-assessments plus 20 answers. 3,192/3,192
  linked and 0 unmatched. 2 fingerprints are shared by two OSF rows, and
  in both cases the rows have the same score. Our transcript-derived score
  **equals SC0 for 3,192/3,192**.
* The remaining 323 OSF participants are not in the public training file.
  They are presumably in Psych-101's held-out portion, but we have not
  verified this.
* Mean score is 10.20/20 (the authors report 10.17 for all 3,515).
  Lowest-quartile scorers estimate 11.3 against an actual 5.8, and the top
  quartile slightly *under*-estimates. This reproduces the published
  Dunning–Kruger pattern (score–gap correlation r = −0.52), which is
  evidence of label validity.

Intensity on 0–4 **is** estimable: the gap is a continuous quantity
(granularity 1/20). All five levels are populated (counts 1065 / 318 / 654
/ 672 / 483).

### 4.2 Anchoring: NOT SUPPORTED

Anchoring needs an anchor value shown before an estimate, plus a
comparison: either an anchor-free control group or random anchor
assignment. **None of the 76 experiment files has such a manipulation.**

The estimation tasks that do exist give no anchor:
- `zhu2020bayesian`: probability judgments about weather events.
- `collsiöö2023MCPL`: multiple-cue judgments.
- `wise2019acomputational`: shock-probability ratings.

The 50% starting position of a rating bar is an interface default, not an
experimental anchor with a control condition. → All anchoring labels are
`NaN` (unassessable).

### 4.3 Framing: NOT SUPPORTED

A framing measure needs objectively equivalent options described in
gain vs. loss (or otherwise reference-shifted) terms, compared across
conditions. Candidates examined:

* **Risky-choice tasks** (`peterson2021using`, `wulff2018description`,
  `krueger2022identifying`, `plonsky2018when`, `frey2017*`): outcomes in
  the gain vs. loss *domain* differ objectively. That is a reflection
  effect, not framing, and there are no equivalent re-descriptions.
* **`ruggeri2022globalizability`** (the closest candidate). It has items
  that look like Loewenstein's delay/speed-up framing: "wait 500$
  immediately or wait 600$ in one year" vs "receive 500$ immediately or
  receive 600$ in one year". Tabulating all 11,937 sessions shows these
  items are **not free choices**. Every "wait"- and "receive"-worded item
  has 100% of responses on the later option (e.g. 3,248/3,248 and
  2,679/2,679), and every "reduce" item 100% on the first option (e.g.
  3,643/3,643). They look like conversion or adaptive-titration artifacts.
  The frame wording the participants actually saw is not recoverable.
  Using them would manufacture a framing effect.
  The "paying" items are a sign effect: losses vs gains with different
  outcomes, not an equivalent-outcome frame.

→ All framing labels are `NaN`.

### 4.4 Confirmation bias: NOT SUPPORTED

The requested definition needs a measured prior belief and evidence that
supports or contradicts it, with the subsequent belief update.

* No experiment elicits a prior belief about a hypothesis and then
  presents supporting/contradicting evidence.
* `wise2019acomputational` (57 participants) has repeated probability
  ratings and shock outcomes. An "update after confirming vs disconfirming
  outcome" measure could be constructed, but:
  - confirmation is confounded with outcome valence (aversive shock);
  - normative updates differ by surprise in a volatile environment;
  - there is no validation of this measure as confirmation bias on these
    data.
* Reinforcement-learning proxies (valence-asymmetric learning rates, e.g.
  `lefebvre2017behavioural`, or chosen/unchosen asymmetry with the
  counterfactual feedback in `peterson2021using`) require per-participant
  model fitting with weak identifiability. In the literature they are
  called a *positivity/optimism* or "confirmatory updating" bias, which is
  not the requested operationalization.

These are listed as future work. → All confirmation labels are `NaN`.

## 5. Status of the seven experiments selected by Person 1

| Experiment | Anchoring | Framing | Confirmation | Overconfidence |
|---|---|---|---|---|
| `jansen2021dunningkruger` | ✗ | ✗ | ✗ | **✓ participant level** (needs the official answer key; not from Person 1's per-trial rows) |
| `peterson2021using` (choices13k) | ✗ | ✗ (domain ≠ frame) | ✗ (RL proxy only, not implemented) | ✗ |
| `wulff2018description` | ✗ | ✗ | ✗ | ✗ |
| `wulff2018sampling` | ✗ | ✗ | ✗ | ✗ |
| `frey2017risk` (BART) | ✗ | ✗ | ✗ | ✗ |
| `frey2017cct` | ✗ | ✗ | ✗ | ✗ |
| `ruggeri2022globalizability` | ✗ | ✗ (items are deterministic artifacts, §4.3) | ✗ | ✗ |

No other experiment among the 76 files in `prompts_training.jsonl` adds
support for any of the four biases (§3, §4).

## 6. Files

* `psych101_experiment_audit.csv`: keyword screen for all 76 experiment files.
* `artifacts/real_dataset_manifest.json`: input hashes, key validation,
  OSF cross-check, split sizes, label distributions.
* Reproduce: `python scripts/download_real_data.py && python scripts/audit_psych101.py && python scripts/build_real_bias_dataset.py`.
