# Real-data audit: original four biases

## Evidence and assessability

| Bias | Real-data level | Evidence and limitations | Released participant labels |
|---|---|---|---:|
| anchoring | population_only | Zhu exp1/exp2: 128 participants, 19,740 responses. Exploratory association with preceding unrelated judgments. Lag1-minus-lag2 = 0.0145, 95% CI [-0.0127, 0.0426], participant-bootstrap p=0.156; placebo comparison inconclusive. Split-half Spearman-Brown -0.044, below 0.5. | 0 |
| framing | unsupported | No equivalent-outcome gain/loss manipulation identified. Outcome-sign differences and numeric/verbal formats are insufficient. Synthetic demonstration remains separate. | 0 |
| confirmation | individual | Garcia exp1-4 and Plonsky exp1 complete feedback: 462 of 562 assessable, 398 positive and 64 negative. | 462 |
| overconfidence | individual | Jansen exp1: post-test estimated score minus official answer-key score, normalized by 20; answer key matches all 3,515 official source rows. | 3,192 |

Anchoring is not a statistically established causal effect or an individual
prediction target. Its bootstrap and reliability analysis are preserved under
the original anchoring ID, with no separate output. Framing and anchoring
labels/intensities stay NaN; unassessable never means negative.

Confirmation uses A = (alpha_CON - alpha_DIS)/(alpha_CON + alpha_DIS). Chosen
positive and forgone negative prediction errors are confirmatory; the opposite
errors are disconfirmatory. MAP fitting includes a separate kappa choice
perseveration parameter. Parsing must succeed, at least 40 feedback trials are
required, and the ML learning-versus-no-learning LR test must have p < .05.
Nonfinite estimates or missing learning signals yield NaN labels and intensities.
The label is 1 for A > 0. Parameter recovery label agreement is 89.4%, exact
intensity agreement 60.8%; these are model-based checks, not predictive model
validation. Confirmation remains `training_status="not_trained"`.

Overconfidence uses the official score and post-test self-estimate for labeling;
its encoder input is restricted to the 20 grammar answers. Pre/post self-reports,
scores, fitted quantities and all label/evidence fields are forbidden inputs.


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

The seven experiments above are Person 1 selections, not the full evidence scope. Garcia and Plonsky provide the confirmation observations, and Zhu provides the exploratory anchoring association summarized above.

Source hashes and official-key validation remain in artifacts/real_dataset_manifest.json. Raw source data and metadata are unchanged.
