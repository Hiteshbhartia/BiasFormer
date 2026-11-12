# Person 4 results summary

All numbers below come from runs executed on 2026-11-12 (Python 3.14.2,
torch 2.14.1+cpu, CPU only). Synthetic and real results are kept apart.

## 1. Which biases can be measured on real Psych-101 data

| Bias | Real-data status | Experiment | Unit | Intensity 0–4 |
|---|---|---|---|---|
| Overconfidence | **Supported and validated** | `jansen2021dunningkruger/exp1.csv` (3,192 participants) | participant | yes, all 5 levels populated |
| Anchoring | **Not supported**: no anchor manipulation or anchor-free control in any of the 76 experiment files | – | – | – |
| Framing | **Not supported**: no equivalent-outcome gain/loss frames; the Ruggeri "wait/receive/reduce" items are deterministic artifacts (100% one-sided responses) | – | – | – |
| Confirmation | **Not supported**: no prior belief + supporting/contradicting evidence design; RL learning-asymmetry proxies are not the requested construct | – | – | – |

## 2. Real dataset (overconfidence)

* Answer key: the official Qualtrics grading (OSF er9ms). It reproduces the
  authors' score SC0 for **3,515/3,515** rows. Psych-101 participants were
  linked by exact 28-field fingerprint (**3,192/3,192**), and the
  transcript-derived score equals SC0 for **3,192/3,192**.
* Labels: 2,127 overconfident (66.6 %) and 1,065 not overconfident.
  Intensity counts 0/1/2/3/4 = 1,065 / 318 / 654 / 672 / 483.
* Split (Person 1's function, 80/10/10, seed 42): train 2,553, validation
  319, test 320. Positive rates are 66.5 / 65.8 / 68.4 %.
* Validity: the Dunning–Kruger pattern is reproduced. The lowest score
  quartile overestimates by 5.5 items on average and the highest by −0.3.

## 3. Real-data training (completed)

**Task.** Predict overconfidence (0/1) and its intensity (0–4) from the
participant's 20 grammar answers only. No self-reports, score or labels
are used as inputs. The other three bias outputs have no valid labels;
they are masked out of the loss and receive no metrics.

**Model.** A 2-layer MLP over 100 one-hot features feeds `BiasHead`, which
has a classification head and a rank-consistent ordinal intensity head.
- Training: AdamW (lr 1e-3, wd 1e-4), batch 64, early stopping on
  validation loss (patience 8, max 60 epochs), positive-class weighting
  from the training labels.
- This MLP is **not** ModernBERT. It is a placeholder encoder used to
  validate the Person 4 heads on real labels.

**Test set (n = 320, evaluated once per seed after model selection on validation):**

| Predictor | AUROC | Balanced acc. | F1 | Intensity QWK | Intensity MAE | Exact acc. | Within ±1 |
|---|---|---|---|---|---|---|---|
| Majority class / mode (train) | 0.500 | 0.500 | 0.813 | 0.000 | 1.778 | 0.316 | 0.428 |
| Logistic regression, same features | 0.708 | 0.594 | 0.801 | 0.424 | 1.200 | 0.388 | 0.613 |
| **MLP + BiasHead, seed 42** | **0.721** | **0.677** | 0.712 | **0.436** | **1.097** | 0.263 | **0.700** |
| MLP + BiasHead, 5 seeds (mean ± sd) | 0.720 ± 0.002 | 0.666 ± 0.008 | 0.716 ± 0.009 | 0.437 ± 0.011 | 1.089 ± 0.008 | 0.262 ± 0.004 | – |

**Validation (n = 319), seed 42:** AUROC 0.655, balanced accuracy 0.611,
QWK 0.431, MAE 1.107.

**How to read this honestly**

* The heads learn a real but modest signal. Answers predict overconfidence
  mainly because they determine the score, and low scorers overestimate
  more.
* The neural model is only slightly better than a logistic regression on
  the same features (AUROC 0.72 vs 0.71). Its gains are mostly in balanced
  accuracy, QWK and MAE.
* F1 is misleading here: 68 % of test participants are positive, so the
  "always overconfident" predictor gets F1 0.81. Use AUROC, balanced
  accuracy, QWK and MAE instead.
* The model's exact intensity accuracy (0.26) is *below* the mode
  predictor (0.32). The ordinal head trades exact hits for smaller errors
  (MAE 1.10 vs 1.78; within-±1 0.70 vs 0.43).
* Validation AUROC (0.66) is lower than test AUROC (0.72). With ~320
  participants per split, differences of this size are expected sampling
  variation. Treat the test numbers as approximate.
* One experiment, one bias, one task: this is **not** evidence about the
  other three biases or about the full BiasFormer model.

Files: `real_data_evaluation.json` (all seeds, val + test, confusion
matrices, reference predictors), `training_history.csv` (seed 42, per-epoch
train/val losses), `artifacts/training_config.json`,
`artifacts/bias_head_jansen_seed42.pt` (50 KB checkpoint, encoder + head).

## 4. Synthetic demonstration (software check only)

`data/sample/synthetic_trials.csv` holds 41 hand-made trials across 4
synthetic experiments. Running `scripts/run_bias_demo.py`:
* All four operationalizations produce labels only in their own synthetic
  experiment:
  - anchoring: 6 labeled (6 positive), 3 unassessable;
  - framing: 12 (12 positive);
  - confirmation: 8 (8 positive);
  - overconfidence: 12 (0 positive).
* An untrained head runs a forward pass and masked loss on random hidden
  states. It is deterministic (seeded).
* The evaluation section scores a **simulated** predictor (20 % label
  flips, ±1 intensity noise), not a model. Macro-F1 0.727 only shows that
  the metric code runs.

**None of the synthetic numbers are performance results.** See
`synthetic_demo_report.json`.

## 5. Tests

`python -m pytest tests/ -q` → **190 passed, 7 warnings**; full log in
`test_results.txt`. The 7 warnings are intentional `UserWarning`s from
metric functions called with fewer than 5 valid labels.
