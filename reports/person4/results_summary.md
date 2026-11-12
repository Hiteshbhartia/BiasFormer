# Person 4 results summary

The original expanded-bias training results below were executed on 2026-11-12 (Windows, Python 3.14.2, torch 2.14.1+cpu). Updated anchoring and confirmation observations come from `three_bias_analysis.json`. Test environments are recorded separately in `test_run_history.md`. Real and synthetic results are kept separate.

**Details**
- `expanded_bias_methodology.md`: per-bias methods and evidence
- `person4_final_implementation_report.md`: architecture, interfaces and
  limitations
- `real_data_evaluation.json`: all training metrics

## 1. Bias coverage on real Psych-101 data

| Bias | Status | Experiment(s) | Participants labeled | Evidence of validity / reliability |
|---|---|---|---|---|
| Overconfidence | **real labels** | jansen2021dunningkruger | 3,192 | Official answer key reproduces authors' scores (3,515/3,515); Dunning–Kruger pattern reproduced |
| Optimism (asymmetric learning) | **real labels** | lefebvre2017behavioural exp1+2 | 65 of 77 | Parameter recovery r = 0.86; perseveration controlled |
| Conjunction/disjunction fallacy | **real labels** | zhu2020bayesian exp1+2 | 128 | Repetition reliability (Spearman-Brown) 0.82 |
| Recency | population effect only | wulff2018sampling | – | P(follow late samples) = 0.583 [0.574, 0.592]; individual reliability ≤ 0.33 |
| Anchoring | exploratory population-level association; inconclusive placebo comparison | zhu2020bayesian exp1+2 | 0 | lag1-minus-lag2 = 0.0145, 95% CI [-0.0127, 0.0426], bootstrap p=0.156; individual reliability -0.044 < 0.5 |
| Framing | unsupported (real data); separate synthetic demo retained | none | 0 | No equivalent gain/loss conditions identified |
| Confirmation | real participant labels; predictive training not run | garcia2023experiential exp1-4; plonsky2018when exp1 | 462 of 562 | Complete-feedback learning-rate asymmetry; separate kappa perseveration parameter |
| 11 further candidates | rejected | – | 0 | See `bias_feasibility_matrix.csv` |

## 2. Label distributions (real)

| Bias | Positive / labeled | Intensity 0/1/2/3/4 | Train / val / test labeled |
|---|---|---|---|
| overconfidence | 2,127 / 3,192 | 1065 / 318 / 654 / 672 / 483 | 2,553 / 319 / 320 |
| optimism | 49 / 65 | 16 / 3 / 14 / 7 / 25 | 50 / 6 / 9 |
| conjunction_fallacy | 117 / 128 | 11 / 24 / 51 / 39 / 3 | 102 / 12 / 14 |

## 3. Real-data training

Only overconfidence meets both training gates: at least 100 labeled
participants in each of validation and test, and a non-leaky input.
Optimism and conjunction fallacy are **not trained**. The reasons, with
counts, are recorded in `real_data_evaluation.json`.

**Overconfidence, test set (n = 320).** Input is the 20 grammar answers;
the encoder is an MLP placeholder.

| Predictor | AUROC | Balanced acc. | F1 | QWK | MAE | Exact | Within ±1 |
|---|---|---|---|---|---|---|---|
| Majority / mode | 0.500 | 0.500 | 0.813 | 0.000 | 1.778 | 0.316 | 0.428 |
| Logistic regression | 0.708 | 0.594 | 0.801 | 0.424 | 1.200 | 0.388 | 0.613 |
| MLP + BiasHead, seed 42 | 0.716 | 0.668 | 0.698 | 0.432 | 1.091 | 0.269 | 0.700 |
| MLP + BiasHead, 5 seeds | 0.719 ± 0.003 | 0.666 ± 0.009 | 0.708 ± 0.015 | 0.440 ± 0.010 | 1.088 ± 0.012 | 0.263 ± 0.008 | 0.702 ± 0.010 |

Validation for seed 42: AUROC 0.653, QWK 0.431.

**How to read this**
- The model shows a modest real signal, only slightly better than logistic
  regression.
- F1 favours the majority predictor because the classes are imbalanced.
- Exact intensity accuracy is below the mode predictor's, although MAE and
  within-±1 accuracy are better.
- The validation/test difference reflects small splits.
- `training_history.csv` holds the per-epoch train/val losses for seed 42.

## 4. Synthetic demonstration (software check only)

`synthetic_demo_report.json` covers 41 synthetic trials. Predictions there
are simulated (20 % label flips, ±1 intensity noise), so its metrics only
exercise the metric code. **These are not performance results.**

## 5. Tests

`test_results.txt` preserves the historical Windows/Python 3.14.2 run: `python -m pytest tests/ -v`, 216 passed and 7 warnings with PyTorch installed. `registry_test_results.txt` preserves the later Windows/Python 3.12 run: 187 passed and three module skips because PyTorch was unavailable. See `test_run_history.md` for exact commands and environments, and `latest_test_results.txt` for the new requirements-installed Windows run. These results describe different code snapshots and environments.

Latest requirements-installed Windows run (Python 3.12.10, PyTorch 2.15.0+cpu): **249 passed, 0 skipped, 10 warnings in 37.68s**. All 249 collected tests ran; see `latest_test_results.txt` for the exact command and full environment.
