# Four-bias methodology (legacy filename)

This path is retained for compatibility. The active research scope is exactly anchoring, framing, confirmation and overconfidence.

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

## Intensity

The ordinal scale is 0 (none), 1 (weak), 2 (moderate), 3 (strong), 4 (very strong).
Thresholds are fixed per measurement and are not comparable across constructs.

| Measure | Cut points |
|---|---|
| Anchoring synthetic ratio | 0.05 / 0.20 / 0.40 / 0.60 |
| Framing synthetic probability difference | 0.05 / 0.15 / 0.30 / 0.50 |
| Confirmation synthetic evidence-update difference | 0.05 / 0.15 / 0.30 / 0.50 |
| Confirmation real normalized learning-rate ratio | 1e-9 / 0.10 / 0.30 / 0.60 |
| Overconfidence normalized score gap | 1e-6 / 0.10 / 0.20 / 0.35 |

The tiny positive first cut points are numerical floors. Missing/nonfinite real
confirmation measurements remain unassessable. The real converter is
`confirmation_learning_asymmetry_to_intensity`; the synthetic converter is
separate. `intensity_scale_definitions.csv` explicitly identifies each source.


See `docs/person4_bias_module.md` for source preprocessing, leakage restrictions, model shapes and commands.
