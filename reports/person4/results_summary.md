# Person 4 results summary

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

## Architecture and training

Classification logits/probabilities have shape `(B, 4)`. Ordinal logits have
shape `(B, 4, 4)` (four cumulative thresholds for five levels), and intensity
predictions have shape `(B, 4)`, values 0-4. Heads reject subsets, reordered
names and additional outputs. Masked losses ignore unassessable targets.

Bias-specific training still uses four columns, masking every target except
the selected task. Checkpoints record all four bias names plus the names of
actually trained tasks; an output slot does not establish trained capability.

The new seed-42 overconfidence baseline uses a placeholder MLP, not ModernBERT.
Test n=320: AUROC 0.721, intensity QWK 0.436. See
`four_bias_real_data_evaluation.json` for exact metrics and validation selection.
The other outputs were not trained in this run. Historical valid overconfidence
results and its one-output checkpoint are retained separately, without weight
conversion or relabeling; they are incompatible with the strict active loader.


Active dataset: 3,882 participants, 3,886 long observations including four audit-only framing rows. Participant labels remain missing for anchoring and framing. Current complete-suite result is recorded in `four_bias_test_results.txt`; historical test totals in `test_run_history.md` are not current collection counts.

Final Windows suite: **233 passed, 0 skipped, 10 warnings in 30.02s (exit 0)**. Python 3.12.10, torch 2.15.0+cpu; requirements installed. Exact command and complete output are in `four_bias_test_results.txt`. Original labels and participant splits match source tables exactly.
