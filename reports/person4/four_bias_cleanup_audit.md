# Four-bias cleanup audit

Scope: Person 4 only. The intended active order is `anchoring`, `framing`,
`confirmation`, `overconfidence`. This document records the audit before
implementation or deletion. The request ends with the incomplete constraint
"Do not delete"; removal decisions remain pending clarification of that line.

## Additional implementations and their dependencies

| Construct | Dedicated implementation | Active consumers and generated evidence | Dependency on an original bias |
|---|---|---|---|
| Optimism / valence-asymmetric learning | `biasformer/psych101_asymmetric_learning.py`; `OPTIMISM_THRESHOLDS` in `bias_intensity.py` | `build_expanded_bias_dataset.py`; registry; `train_real_bias.py` candidate configuration; `test_expanded_biases.py`; `optimism_fits.csv`; expanded analysis and label table | Confirmation imports neither this module nor its thresholds. Keep confirmation's independent learning-rate threshold constant and separate kappa parameter. |
| Conjunction/disjunction fallacy | `biasformer/psych101_conjunction.py`; `CONJUNCTION_THRESHOLDS` | Expanded builder, registry, expanded tests, `conjunction_measures.csv`, expanded analysis and label table | Shares Zhu source experiments with exploratory anchoring, but no code dependency. Preserve the raw Zhu transcripts. |
| Recency | `biasformer/psych101_recency.py`; `RECENCY_THRESHOLDS` | Expanded builder, registry, expanded tests, `recency_participants.csv`, expanded analysis | No original-bias module imports the recency implementation. |
| Incidental anchoring | `biasformer/psych101_anchoring.py`; anchoring observations in `bias_observations.py` and `build_three_bias_dataset.py` | `anchoring_participants.csv`; `three_bias_analysis.json`; anchoring tests | Already uses the original `anchoring` ID, not a separate output. Preserve valid exploratory evidence under that ID only; no new construct, trained predictor, or individual label is justified. |

Other candidate-only references occur in the registry feasibility list and
reports: negativity, representativeness, loss aversion, ambiguity aversion,
status quo, sunk cost, hindsight, availability, bandwagon, base-rate neglect,
endowment, planning fallacy and choice-supportive bias. They have no separate
active label-building modules. The active feasibility matrix must shrink to
the four original biases; historical preservation depends on the missing
deletion constraint.

The confirmation module's four-learning-rate confirmation-versus-positivity
check is a construct-validity diagnostic for confirmation, not another bias
output. Its learning model, priors, complete-feedback parsing and kappa
perseveration control are needed for the retained confirmation implementation.

## Registry, heads, training and checkpoint findings

- The registry contains seven entries: the original four plus optimism,
  conjunction fallacy and recency. `EXTENDED_BIAS_NAMES` contains six outputs.
- `bias_intensity.py` contains three extra threshold constants. Its generic
  converters, missing-value handling and real confirmation mapping are shared
  and must remain.
- `bias_heads.py` defaults to four biases but accepts arbitrary names and
  dimensions. Expanded tests explicitly build six-output heads.
- `training.py` infers the head size from target-column count and allows
  arbitrary `TrainConfig.bias_names`. Saving/loading preserves that variable
  schema. These paths need a strict four-bias order and shape contract.
- `train_real_bias.py` lists the removed learning/fallacy candidates and trains
  overconfidence through a one-output head. `train_three_bias.py` trains
  confirmation through a one-output head. Both need four-column targets with
  masks and matching four-output checkpoints, even for bias-specific training.
- The checked checkpoint files
  `reports/person4/artifacts/bias_head_overconfidence_seed42.pt` and
  `output/real_bias/training/checkpoint_overconfidence_seed42.pt` both declare
  only `['overconfidence']`. They cannot be relabelled as four-output trained
  models. Replacement or explicit retirement is required; predictive training
  status must reflect the resulting actual run.
- `bias_metrics.py` has generic binary/ordinal evaluation helpers, including
  functions named `binary_extended_metrics` and `ordinal_extended_metrics`.
  They are used by retained training scripts and are not additional-bias
  metrics. Preserve their calculations rather than deleting them by name.
- Preserve `bias_losses.py`, NaN masks, generic ordinal scale 0–4, feature
  preprocessing, and the Person 2/3/5 interfaces. `run_pipeline.py` belongs to
  Person 1; reuse its participant split utility without modifying that file.

## Dataset and source-data findings

The current `output/real_bias/bias_labels_all.parquet` has 3,397 rows:
3,192 Jansen, 77 Lefebvre and 128 Zhu participants. It contains six binary
label/intensity pairs, including optimism and conjunction fallacy. Confirmation
observations are in a separate table, so deleting extra columns alone would
not create the requested complete four-bias dataset.

The replacement active builder must combine retained overconfidence and
confirmation observations, keep anchoring/framing unassessable as appropriate,
preserve provenance and participant-level splits, and reject extra target
columns. Confirmation currently has 462 assessable participants among 562
candidates. Its label-defining feedback trials must remain excluded from
predictive features. Grammar self-assessments/scores must remain excluded
from overconfidence inputs.

Additional-only generated files identified under `output/real_bias` are
`optimism_fits.csv`, `conjunction_measures.csv` and `recency_participants.csv`.
`bias_labels_all.csv`/`.parquet` and the training evaluation/config outputs are
mixed artifacts that require rebuilding or filtering, not indiscriminate
deletion. The raw Psych-101 download, Jansen answer-key/source data, synthetic
four-bias fixtures, confirmation fits and anchoring bootstrap/reliability
evidence are useful retained sources.

## Tests and documentation inventory

`tests/test_expanded_biases.py` combines extra-bias tests with useful generic
head/checkpoint/masked-training tests. Replace its useful coverage with strict
four-output tests before retiring the extra-bias cases. Update
`test_registry_real_evidence.py`; preserve original-four parser, leakage,
assessability, split, intensity, loss, metric and integration coverage.

Additional-bias documentation appears in `README.md`,
`docs/person4_bias_module.md`, the registry-derived CSVs, and Person 4 reports,
especially `expanded_bias_analysis.json`, `expanded_bias_methodology.md`,
`person4_final_implementation_report.md`, `results_summary.md` and
`real_data_evaluation.json`. Historical test logs also mention removed tests.
They are evidence of past runs, not active implementation, and must not be
silently rewritten as new four-bias results. Their final retention/removal
policy needs the missing instruction.

No implementation files, datasets, checkpoints or historical logs were deleted
during this audit. No commit or push was performed.
