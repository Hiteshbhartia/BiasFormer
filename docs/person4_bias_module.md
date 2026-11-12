# Person 4: four-bias framework

The only active bias IDs, in output/target order, are `anchoring`, `framing`,
`confirmation`, `overconfidence`. `bias_schema.py` defines this immutable
contract; registry, heads, training, inference and dataset exports follow it.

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

## Data and leakage

`build_real_bias_dataset.py` validates the Jansen answer key and exports source
participants/trials. `build_three_bias_dataset.py` builds original anchoring,
framing and confirmation evidence. `build_four_bias_dataset.py` assembles their
validated source tables without refitting or inventing labels. The legacy
`build_expanded_bias_dataset.py` command forwards to this four-bias builder.

The active wide dataset has 3,882 participant rows, eight target columns,
participant identifiers, preserved source splits, per-bias reasons and evidence.
All other label pairs for a participant remain NaN. The long observation table
has 3,886 rows, including four unsupported framing audit rows with participant
ID `*`; those four audit rows are excluded from participant training data.
Participant IDs are scoped by experiment. No participant crosses a split within
an experiment. Raw Psych-101, experiment metadata and source tables are preserved.

The target/evidence table is not an encoder feature matrix. Confirmation inputs
use only separate no-feedback choices or later task phases; feedback-defined
labels and fitted parameters must never be read by the predictor. Feature
imputation and standardization are fitted on training folds only.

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

## Reproduction

```powershell
python -m pip install -r requirements.txt
python scripts/download_real_data.py
python scripts/build_real_bias_dataset.py
python scripts/build_three_bias_dataset.py --workers 8
python scripts/build_four_bias_dataset.py
python scripts/train_real_bias.py --seeds 42
python -m pytest tests/ -v -rs -p no:cacheprovider --basetemp output/pytest_four_bias_final
```

Validated source tables already present can be assembled without repeating the
expensive behavioral fits. `train_three_bias.py` is a separate optional
confirmation predictive-training pipeline; its existence is not evidence of a
completed training run. Any future run must report its actual metrics.

## Integration boundaries

```python
from biasformer.bias_heads import BiasHead
from biasformer.bias_schema import BIAS_NAMES
from biasformer.training import make_target_tensors

head = BiasHead(hidden_dim=768, bias_names=list(BIAS_NAMES))
outputs = head(pooled_encoder_output)  # Person 2 supplies the encoder
loss = head.compute_loss(outputs, make_target_tensors(y_cls, y_int))["total_loss"]
predictions = head.predict(pooled_encoder_output)
```

All four-column targets and masks use the canonical order. Person 2's encoder,
Person 3's feedback/RL implementation, Person 1's pipeline and Person 5's
integration responsibilities are unchanged. A companion prediction or shared
encoder does not remove target-leakage constraints. No joint ModernBERT result
is claimed. Metrics are reported per bias, never averaged across bias scales.
