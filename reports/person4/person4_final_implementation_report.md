# Person 4: final implementation report

**Role.** Cognitive-bias identification and intensity estimation:
operationalization, labeling, dataset suitability, bias-specific heads and
losses, bias-specific training, evaluation and documentation.

**Out of scope.** Person 2's ModernBERT encoder, Person 3's feedback/RL
module and Person 5's integration, ablations and statistics were not
modified or taken over. Person 3's work lives on branch
`person-3-reward-feedback` and is untouched.

This report supersedes `person4_implementation_report.md` (commit
`e3dcc27`), which is kept for history.

## 1. Audit of the previous state (commit e3dcc27)

| Area | Before | Gap found | Now |
|---|---|---|---|
| Biases with real labels | overconfidence | Only 1 of 4; no search beyond the original four | **4**: confirmation, overconfidence, optimism, conjunction fallacy; exploratory anchoring association and recency at population level |
| Candidate analysis | 4 biases audited | 15 candidates not examined | 19 rows in `bias_feasibility_matrix.csv` |
| Heads | Number of outputs implicitly fixed at 4 by name list | Not configurable by name; checkpoints did not store the bias set | `BiasHead(bias_names=...)`, validation, `head.config()` stored in checkpoints; old checkpoints still load |
| Intensity | Per-bias thresholds | No common meaning; no behavioural interpretation per level; thresholds duplicated | Registry with common 0–4 semantics, per-level meaning, single threshold source |
| Training | Overconfidence only, hard-coded 4-column targets | Not bias-generic; no rule for when *not* to train | Bias-specific script with sample-size and leakage gates |
| Tests | 190 (historical) | New operationalizations need regression coverage | Latest Windows run with requirements installed: **249 passed, no skips**. Historical runs: **216 passed** with PyTorch and **187 passed, 3 skipped** without PyTorch; see `test_run_history.md` |

## 2. What Person 4 delivers

### 2.1 Bias library (`biasformer/bias_registry.py`)

| Bias | Status | Module | Unit |
|---|---|---|---|
| anchoring | exploratory population-level association; inconclusive placebo comparison; no individual labels | `psych101_anchoring` | participant × query fixed effects, pooled |
| framing | unsupported on real data; synthetic demo retained separately | `synthetic_module=bias_labels.label_framing` | synthetic participant |
| confirmation | real labels for assessable participants; predictive training not run | `psych101_confirmation` | participant, feedback trials only |
| overconfidence | **real** | `psych101_overconfidence` | participant |
| optimism | **real** | `psych101_asymmetric_learning` | participant |
| conjunction_fallacy | **real** | `psych101_conjunction` | participant |
| recency | population level only | `psych101_recency` | population |

Each registry entry records:
- the construct, the experiments and the measurement;
- the label rule and the a-priori thresholds;
- the behavioural meaning of each level;
- the **inputs that must never reach the encoder**;
- the reliability evidence and the references.

`EXTENDED_BIAS_NAMES` lists the six model outputs, with the original four
first so that existing code keeps its column order.

### 2.2 Labels with provenance

- `output/real_bias/bias_labels_all.parquet` has 3,397 participants, six
  label/intensity pairs, raw measurements, per-bias reasons, a source field
  and Person 1's split.
- Unassessable or not-measured means NaN, never 0.
- Reasons are machine-readable strings, for example
  `optimism:unassessable:no_learning_signal(LR p=0.41)`.

### 2.3 Model components

- **`BiasHead`**: a multi-label classification head with K outputs and a
  rank-consistent ordinal intensity head (K × 4 cumulative logits, per-bias
  ordered thresholds).
  - `bias_names` sets K and the column order; `n_biases` remains for
    backward compatibility.
  - Shapes are documented in the module header.
- **Losses**: `MaskedBCEWithLogitsLoss` and `MaskedOrdinalLoss` (CORAL,
  computed from logits).
  - Masked entries contribute exactly zero gradient, which is tested for
    partially labeled batches.
  - `pos_weight` is a buffer, so it follows the module's device.
- **`biasformer/training.py`** provides:
  - `make_target_tensors`: NaN → mask, with value checks;
  - `positive_class_weights`: computed from training labels only;
  - `fit`: seeded, AdamW, gradient clipping, early stopping on validation
    loss;
  - `predict_arrays`;
  - `save_checkpoint` / `load_checkpoint`, which store the training config
    and head config, including bias names.
- **Metrics**: per bias. Classification uses P/R/F1, AUROC, balanced
  accuracy and Brier score; intensity uses MAE, QWK, exact accuracy and
  within-one accuracy. Biases are never pooled.

## 3. Real-data results

### 3.1 Labels

| Bias | Participants | Labeled | Positive | Unassessable | Intensity 0/1/2/3/4 | Reliability |
|---|---|---|---|---|---|---|
| overconfidence | 3,192 | 3,192 | 2,127 (66.6 %) | 0 | 1065/318/654/672/483 | Key validated 3,515/3,515 |
| optimism | 77 | 65 | 49 (75.4 %) | 12 | 16/3/14/7/25 | Recovery r = 0.86, agreement 83 % |
| conjunction_fallacy | 128 | 128 | 117 (91.4 %) | 0 | 11/24/51/39/3 | Spearman-Brown 0.82 |
| recency | 3,942 | – | – | – | – | Population P(late) = 0.583 [0.574, 0.592]; individual Spearman-Brown ≤ 0.33 → no labels |

### 3.2 Training (bias-specific baselines)

Training has two gates:
1. Both the validation and the test split need **≥ 100 labeled
   participants**.
2. A **non-leaky input** must exist.

| Bias | Trained? | Why |
|---|---|---|
| overconfidence | **yes**, 5 seeds | 2,553 / 319 / 320 participants; input = 20 grammar answers (self-reports excluded) |
| optimism | **no** | Validation 6 and test 9 labeled participants; the label is a fit of the entire choice/outcome sequence, so there is no separate behaviour to use as input |
| conjunction_fallacy | **no** | Validation 12 and test 14; the label is a function of all the participant's estimates |

**Overconfidence, test set (n = 320).** The encoder is an MLP placeholder,
not ModernBERT.

| Predictor | AUROC | Balanced acc. | QWK | MAE | Within ±1 |
|---|---|---|---|---|---|
| Majority / mode | 0.500 | 0.500 | 0.000 | 1.778 | 0.428 |
| Logistic regression | 0.708 | 0.594 | 0.424 | 1.200 | 0.613 |
| **MLP + BiasHead, 5 seeds** | **0.719 ± 0.003** | **0.666 ± 0.009** | **0.440 ± 0.010** | **1.088 ± 0.012** | **0.702 ± 0.010** |

- Validation, seed 42: AUROC 0.653, QWK 0.431.
- Seed 42 reproduces bit-for-bit.
- This run uses a single-output head (`bias_names=["overconfidence"]`).
  The earlier e3dcc27 run used a four-output head with three masked
  outputs and gave AUROC 0.720 ± 0.002.
- **Honest reading:**
  - The model is only slightly above logistic regression.
  - F1 favours the majority predictor (0.81), because 68 % of the test set
    is positive.
  - Exact intensity accuracy (0.26) is below the mode predictor's (0.32).

## 4. Integration interface for Person 5

```python
from biasformer.bias_heads import BiasHead
from biasformer.bias_registry import EXTENDED_BIAS_NAMES, REGISTRY
from biasformer.training import make_target_tensors, positive_class_weights

labels = pd.read_parquet("output/real_bias/bias_labels_all.parquet")
y_cls = labels[[f"bias_{b}" for b in EXTENDED_BIAS_NAMES]].to_numpy(float)              # (N, 6), NaN = masked
y_int = labels[[f"bias_{b}_intensity" for b in EXTENDED_BIAS_NAMES]].to_numpy(float)

head = BiasHead(hidden_dim=encoder_hidden,                # Person 2's pooled size (e.g. 768)
                bias_names=EXTENDED_BIAS_NAMES,
                pos_weight=positive_class_weights(y_cls[labels.split == "train"]))
out = head(pooled)                                        # pooled: (B, H) from Person 2's encoder
loss = head.compute_loss(out, make_target_tensors(y_cls[idx], y_int[idx], device=pooled.device))["total_loss"]
preds = head.predict(pooled)   # cls_probs (B,6), cls_preds (B,6), int_preds (B,6) ∈ {0..4}, bias_names
```

**Rules for integration**
1. **Never feed label-defining content to the encoder.** For each bias,
   `REGISTRY[b].forbidden_inputs` lists it:
   - overconfidence: every `You say <<…>>` self-assessment and its
     question;
   - optimism: the entire choice/outcome sequence, which the label is
     fitted from;
   - conjunction fallacy: every probability estimate.

   For optimism and conjunction, a transcript-reading model would
   recompute the label rather than predict it. Using them as targets only
   makes sense with inputs from *other* behaviour, which Psych-101 does not
   provide for the same participants.
2. Labels are per participant. Pool over the session; do not copy a
   participant label onto every trial as trial-level evidence.
3. Report metrics **per bias**. Never average QWK or AUROC across biases,
   because their scales differ.
4. With N = 65 (optimism) and N = 128 (conjunction fallacy), held-out
   metrics will have very wide uncertainty. Cross-validation or a pooled
   analysis is a Person 5 decision.
5. Recency is a group-level result
   (`expanded_bias_analysis.json["recency"]`). It is not a model target.

## 5. Research-quality review

These checks were run on the actual label table, and all passed:

| Check | Result |
|---|---|
| Every bias has a defensible operational definition | Yes: registry plus methodology documents, each tied to a published construct |
| Every label is traceable | 3,192 + 65 + 128 labeled rows, each with a reason string naming its measurement; input SHA-256s in the manifests |
| Unassessable ≠ negative | Label and intensity are NaN together for every bias; the 12 no-learning optimism participants are NaN with a reason |
| Label ⇔ intensity consistency | label = 1 ⇔ intensity ≥ 1 for all six biases (asserted at build time) |
| Labels only on supporting experiments | Every labeled row belongs to one of its bias's registry experiments |
| No target leakage | The overconfidence input excludes self-reports and score (`check_no_leakage`); the other biases are not trained because no non-leaky input exists |
| No participant leakage | 0 participants in more than one split; 0 duplicate rows |
| No synthetic inflation | 0 synthetic rows in the real table; synthetic results live only in `synthetic_demo_report.json` |
| Reproducibility | Seeded; seed 42 reruns are identical; downloads are hash-verified |
| Reliability before release | Recency rejected at participant level on reliability grounds |

## 6. Remaining limitations, and what data would fix them

| Limitation | What would resolve it |
|---|---|
| Anchoring has population analysis but no released individual labels | Reliable repeated incidental-anchor measurements; split-half Spearman-Brown ≥ 0.5 and a validated individual mapping before release |
| Confirmation labels are model-dependent learning asymmetries | Complete-feedback learning, assessability tests, parameter recovery and four-rate confirmation-versus-positivity checks; label generation does not establish predictive performance |
| Framing remains unsupported | Actually equivalent gain/loss conditions; different outcome domains and numeric/verbal formats do not suffice |
| Optimism: N = 77, model-dependent, boundary estimates (β at bound 25/65; α− ≈ 0 in 10/65) | Hierarchical or MAP fitting; more participants (e.g. Palminteri et al. 2017 complete-feedback datasets); behavioural model comparison |
| Conjunction fallacy: mechanism unidentified; 91 % positive; N = 128 | Narrative (Linda-type) problems for the representativeness mechanism; larger samples |
| Recency: individual reliability ≤ 0.33 | Fixed-length, experimenter-controlled sample sequences with many discordant problems per participant |
| Loss and ambiguity aversion not measurable per participant | Dedicated mixed-gamble accept/reject designs and Ellsberg paired choices |
| Overconfidence measured on one 20-item test | Item-level confidence ratings, which would allow calibration and overprecision |
| No experiment provides two biases for the same participant | Multi-task designs, or human annotation of a shared subset; needed before a joint multi-bias model can be validated |
| Encoder is a placeholder MLP | Person 5 connects Person 2's ModernBERT through the interface in §4 |
| No confidence intervals or significance tests on model metrics | Person 5's statistical analysis |

## 7. Files

**New code**
- `biasformer/bias_registry.py`
- `biasformer/psych101_asymmetric_learning.py`
- `biasformer/psych101_conjunction.py`
- `biasformer/psych101_recency.py`
- `scripts/build_expanded_bias_dataset.py`

**Changed code**
- `biasformer/bias_heads.py`: `bias_names`, `config()`, shape documentation.
- `biasformer/training.py`: `bias_names` in the config; checkpoints store
  the head config; old checkpoints still load.
- `biasformer/bias_intensity.py`: optimism, conjunction and recency
  thresholds.
- `scripts/train_real_bias.py`: bias-generic, with gates.

**Tests:** `tests/test_expanded_biases.py`, 26 tests.

**Reports**
- `bias_feasibility_matrix.csv`
- `expanded_bias_methodology.md`
- `expanded_bias_analysis.json`
- `intensity_scale_definitions.csv`
- `real_data_evaluation.json`
- `training_history.csv`
- `test_results.txt`
- `artifacts/bias_head_overconfidence_seed42.pt`, which replaces
  `bias_head_jansen_seed42.pt` and now stores its bias set.

**Reproduce**
```
python -m pip install -r requirements.txt
python scripts/download_real_data.py
python scripts/build_real_bias_dataset.py
python scripts/build_expanded_bias_dataset.py      # ~6 min (RL fits + recovery)
python scripts/train_real_bias.py                  # ~1 min
python -m pytest tests/ -q
```

## 8. Registry correction and current real-data analysis (12 November 2026)

The latest completed outputs of `scripts/build_three_bias_dataset.py` use the local real Psych-101 transcripts (seeded defaults, 1,000 participant bootstrap resamples, parameter recovery enabled). A duplicate rerun started during this correction was stopped once those completed outputs became available. The builder generates observations and behavioural model fits; it does not train a participant-level predictive model. Anchoring and confirmation remain `training_status="not_trained"`.

### Confirmation: participant labels

462 of 562 participants are assessable. All other participants retain NaN label and intensity with a reason; they are not negatives.

| Experiment | Candidates | Assessable | Positive | Negative | Median feedback trials |
|---|---:|---:|---:|---:|---:|
| garcia2023experiential/exp1.csv | 87 | 60 | 55 | 5 | 120 |
| garcia2023experiential/exp2.csv | 87 | 73 | 56 | 17 | 120 |
| garcia2023experiential/exp3.csv | 86 | 79 | 71 | 8 | 120 |
| garcia2023experiential/exp4.csv | 86 | 71 | 58 | 13 | 120 |
| plonsky2018when/exp1.csv | 216 | 179 | 158 | 21 | 600 |

The measure is A = (alpha_CON - alpha_DIS)/(alpha_CON + alpha_DIS): faster learning from chosen-positive or forgone-negative prediction errors than from chosen-negative or forgone-positive errors. A separate kappa models ordinary choice perseveration. Fits use feedback trials only, MAP parameter estimation and an ML learning-versus-no-learning LR gate (p < .05); parsing must succeed and at least 40 feedback trials are required.

Intensity uses learning-rate cut points `(1e-9, 0.10, 0.30, 0.60)`, with negative A clamped to zero and nonfinite A unassessable. The tiny first cut point is the implementation numerical floor. The synthetic evidence-update measure retains `(0.05, 0.15, 0.30, 0.50)` through its separate converter. `REAL_BIAS_INTENSITY_MAP["confirmation"]`, the real module and registry documentation use the learning-rate converter; `get_threshold_documentation(source="real")` makes the scale explicit. No predictive training or predictive validation is implied by fitting the behavioural label model.

Parameter recovery (simulation on empirical outcome pools, not independent predictive validation):

```json
{
  "n_simulated": 462,
  "n_recovered_learning_detected": 441,
  "asymmetry_pearson_r": 0.7632765035814293,
  "asymmetry_spearman_r": 0.754741540839,
  "label_agreement": 0.8939393939393939,
  "intensity_exact_agreement": 0.6082251082251082,
  "by_family": {
    "garcia2023": {
      "n": 283,
      "asymmetry_pearson_r": 0.6948805517435528,
      "label_agreement": 0.8657243816254417
    },
    "cpc18": {
      "n": 179,
      "asymmetry_pearson_r": 0.8439560000637406,
      "label_agreement": 0.9385474860335196
    }
  }
}
```

Four-rate confirmation-versus-positivity check (group level; factual positive-minus-negative and counterfactual negative-minus-positive must both be positive for the confirmatory pattern):

```json
{
  "cpc18": {
    "n": 179,
    "factual_pos_minus_neg": {
      "median": 0.07460588996493547,
      "share_positive": 0.8044692737430168,
      "wilcoxon_p": 8.226955445583221e-11
    },
    "counterfactual_neg_minus_pos": {
      "median": 0.23940089943082615,
      "share_positive": 0.888268156424581,
      "wilcoxon_p": 2.475399326076269e-22
    },
    "pattern": "confirmation (both asymmetries in confirmatory direction)"
  },
  "garcia2023": {
    "n": 283,
    "factual_pos_minus_neg": {
      "median": 0.11128486759169487,
      "share_positive": 0.6325088339222615,
      "wilcoxon_p": 1.2001287370433734e-08
    },
    "counterfactual_neg_minus_pos": {
      "median": 0.1128218653993251,
      "share_positive": 0.7102473498233216,
      "wilcoxon_p": 3.258976372167799e-19
    },
    "pattern": "confirmation (both asymmetries in confirmatory direction)"
  }
}
```

Limitations: learning-rate labels are conditional on the RL model and priors; the LR gate detects learning, not the reliability of each asymmetry. Parameter recovery and the four-rate check limit interpretation and do not establish an independent trait or a trained classifier. The feedback-only input restriction must be preserved in any later predictive run.
A separate parse-only audit of all 562 candidates found no Garcia parse issues and seven Plonsky participants with parse issues; all candidates had at least 40 parsed feedback trials. Parse-issue participants must remain unassessable even when the remaining parsed trial count is sufficient.

### Anchoring: exploratory population-level association

Zhu exp1/exp2 contribute 128 participants, 19740 responses and 10659 usable unrelated lag-1 fixed-effects transitions. The analysis explores the population-level association with preceding unrelated judgments as a candidate incidental-anchoring signature. It does not statistically establish incidental anchoring. Within-participant/query fixed effects control query baseline and session position; lag 2 is a placebo.

```json
{
  "lag1_slope": 0.03477978515058678,
  "lag1_n": 10659,
  "lag1_ci95": [
    0.016915758192964144,
    0.05104339817668056
  ],
  "lag2_placebo_slope": 0.020247571947599623,
  "lag2_n": 10613,
  "lag2_ci95": [
    -0.00020528907139937238,
    0.04159786205763099
  ],
  "lag1_minus_lag2": 0.014532213202987157,
  "lag1_minus_lag2_ci95": [
    -0.0126818402334681,
    0.04257867064236913
  ],
  "bootstrap_p_lag1_le_lag2": 0.156,
  "bootstrap": "1000 participant-level resamples",
  "scale": "fraction of the distance to the previous response (0 = none, 1 = full assimilation)"
}
```

Participant split-half reliability: {"n": 127, "split_half_r": -0.021514338846383114, "spearman_brown": -0.04397476570278628, "individual_labels_released": false, "release_threshold": 0.5}. The release threshold is Spearman-Brown ≥ 0.5. Individual slopes are diagnostics, not released participant labels; `real_data_level="population_only"`. An individual intensity mapping remains unimplemented. The synthetic anchoring intensity scale in the CSV is explicitly marked synthetic. The bootstrap resamples participants; it does not validate an individual predictor or remove every possible serial-dependence confound.

The lag-1 slope is 0.0348 (95% participant-bootstrap CI 0.0169–0.0510), but lag-1 minus lag-2 is 0.0145 with CI −0.0127–0.0426 and bootstrap p=0.156. The placebo contrast therefore does not establish a lag-1-specific effect; this is an exploratory population-level association with an inconclusive placebo comparison, not statistically established incidental anchoring. No individual labels are released.

### Framing and validation

Framing remains unsupported: the design audit does not identify equivalent gain/loss conditions. Outcome-sign differences and numeric/verbal presentation are insufficient. Observation rows remain unassessable, with NaN targets.

The feasibility and intensity CSVs are regenerated from the registry. Existing real-data levels for overconfidence, optimism, conjunction and recency are aligned with their existing statuses so documentation does not misidentify their evidence as synthetic. Person 2, Person 3 and Person 5 files are untouched.

Direct checks of all 694 generated observations passed: 462 assessable confirmation rows, NaN label and intensity for all unassessable observations, label/intensity consistency, and exact agreement of every assessable confirmation intensity with the real learning-rate converter. The observation table has 562 confirmation rows, 128 population-only anchoring rows and four unsupported framing audit rows.

The historical Python 3.12 run is recorded in `registry_test_results.txt`; PyTorch-dependent modules were skipped because PyTorch was unavailable in that environment. The initial run encountered temporary-directory permissions and a pandas string-dtype assertion; workspace-local temporary files and a dtype-independent assertion resolved those issues. That report described the state before commit `e38ae74`; these final scientific corrections remain uncommitted and unpushed pending approval.

Historical PyTorch-unavailable command (Windows, Python 3.12): `python -m pytest -q -rs -p no:cacheprovider --basetemp output/pytest_registry_evidence`. Result: **187 passed, 3 skipped, 10 warnings in 25.44s**. The three skips are entire PyTorch-dependent modules (`test_bias_heads_losses.py`, `test_expanded_biases.py`, `test_training.py`); those tests were not executed. Registry coverage lives in the separate, non-PyTorch `test_registry_real_evidence.py`.

## 9. Final scientific/documentation corrections

Anchoring remains an exploratory population-level association with an inconclusive placebo comparison: difference 0.0145, 95% CI [-0.0127, 0.0426], bootstrap p=0.156. Existing bootstrap and reliability results are unchanged; no individual labels are released. Framing now uses registry status `unsupported`, with its synthetic demo retained in `synthetic_module`. Confirmation remains unchanged: 462 assessable participants, separate kappa perseveration parameter, and `training_status="not_trained"`.

Test provenance, exact commands, historical environments and the latest requirements-installed Windows run are documented separately in `test_run_history.md` and `latest_test_results.txt`. Neither historical test log has been overwritten.

Latest complete Windows run: **249 collected, 249 passed, no skips, 10 warnings in 37.68s; exit code 0**. Environment: Windows 11 build 10.0.26300, Python 3.12.10, PyTorch 2.15.0+cpu, pandas 3.0.3. All requirements are satisfied and all PyTorch-dependent test modules executed. Exact command, full package versions and output are in `latest_test_results.txt`; `test_run_history.md` distinguishes this run from the preserved 216-test Windows/Python 3.14.2 log and the 187-passed/3-skipped Windows/Python 3.12 log. No real-data predictive model was trained.
