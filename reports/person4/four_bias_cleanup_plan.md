# Four-bias cleanup: exact proposed file changes

Status: proposed, awaiting approval. No deletion or implementation change has
been made. The only new files so far are this plan and the dependency audit.

## Files proposed for deletion

| Exact path | Dependency check and reason |
|---|---|
| `biasformer/psych101_asymmetric_learning.py` | Imported only by the extra-bias builder and expanded tests; referenced by the registry. Remove those consumers first. Confirmation has its own independent implementation and threshold constant. |
| `biasformer/psych101_conjunction.py` | Imported only by the extra-bias builder and expanded tests; referenced by the registry. The anchoring module does not import it. Keep shared raw Zhu transcripts. |
| `biasformer/psych101_recency.py` | Imported only by the extra-bias builder and expanded tests; referenced by the registry. No original-four implementation imports it. |
| `output/real_bias/optimism_fits.csv` | Generated output of the retired optimism implementation; no retained original-four feature builder consumes it. |
| `output/real_bias/conjunction_measures.csv` | Generated output of the retired fallacy implementation; anchoring reads raw transcripts independently. |
| `output/real_bias/recency_participants.csv` | Generated output of the retired recency implementation; no retained original-four pipeline consumes it. |

The last three files are local generated outputs ignored by Git, not raw
source data. Immediately before each deletion, recheck references and resolve
the exact path within this workspace. If another team's dependency is found,
retain that file and report the conflict rather than deleting it.

## Existing source, scripts and tests proposed for modification

| Exact path | Proposed change |
|---|---|
| `biasformer/bias_registry.py` | Exactly four entries and four feasibility rows; remove extra-bias names and thresholds; retain honest statuses, assessability and exploratory anchoring evidence. |
| `biasformer/bias_intensity.py` | Remove only optimism, conjunction and recency constants/references; retain original-four converters and separate real confirmation-learning thresholds. |
| `biasformer/bias_heads.py` | Enforce four outputs in canonical order for classification, ordinal predictions, configuration and inference; reject arbitrary/subset/six-output heads. |
| `biasformer/training.py` | Enforce the four-column target/checkpoint contract; preserve masked losses and generic training utilities. Reject unsupported active checkpoint schemas without overwriting historical checkpoints. |
| `biasformer/bias_labels.py` | Use the canonical four-bias schema while preserving all four labeling implementations and provenance. |
| `biasformer/bias_metrics.py` | Share the canonical four-bias schema; retain generic metric calculations used by the original four. The word `extended` in a generic metric function name is not grounds for deletion. |
| `biasformer/psych101_confirmation.py` | Documentation-only removal of comparisons to retired biases; preserve fitting, parsers, assessability, separate kappa, recovery and the 462 existing assessable labels. |
| `scripts/build_expanded_bias_dataset.py` | Remove extra-bias logic while preserving required functionality through a four-bias-only compatibility entry point. It must no longer generate extra targets or outputs. |
| `scripts/build_real_bias_dataset.py` | Correct scope/entry-point documentation; preserve Jansen source validation, leakage checks and participant preprocessing. |
| `scripts/build_three_bias_dataset.py` | Keep original anchoring/framing/confirmation evidence generation; make its relationship to the unified four-bias builder explicit and keep all outputs original-four-only. |
| `scripts/train_real_bias.py` | Remove extra-bias candidates; use four-column masked targets and correct output indices. Write new four-output training artifacts to a separate location. |
| `scripts/train_three_bias.py` | Keep confirmation features and validation; use the same four-output order with other targets masked. Preserve no-label gates and avoid overwriting prior valid artifacts. |
| `tests/test_expanded_biases.py` | Remove only extra-bias cases; retain and adapt useful registry, head, checkpoint and masked-training tests to exactly four outputs. The legacy filename will not enable any expanded scope. |
| `tests/test_registry_real_evidence.py` | Assert exactly four entries, status/experiment/intensity rules, no removed targets and preserved confirmation/anchoring evidence. |
| `tests/test_bias_heads_losses.py` | Add or adjust strict four-output/order rejection checks while retaining masked-loss coverage. |
| `tests/test_training.py` | Check four-column training, checkpoint metadata, inference order and rejection of incompatible active schemas. |

## Existing documentation proposed for modification

- `README.md` — edit only Person 4's package tree, bias coverage, dataset,
  training, testing and reproduction sections; preserve other contributors'
  content and responsibilities.
- `docs/person4_bias_module.md` — original-four-only operationalization,
  architecture, leakage, dataset and integration documentation.
- `reports/person4/bias_feasibility_matrix.csv` — regenerate four rows.
- `reports/person4/intensity_scale_definitions.csv` — regenerate 20 rows.
- `reports/person4/expanded_bias_methodology.md` — retain required four-bias
  methodology, remove unwanted active methods; explain the legacy filename.
- `reports/person4/person4_final_implementation_report.md` — replace active
  expanded-scope claims with the four-bias contribution and actual checks.
- `reports/person4/results_summary.md` — four-bias coverage and clearly
  separated historical versus new predictive results.
- `reports/person4/test_run_history.md` — append the new run; retain all
  historical test results and their environments.
- `reports/person4/four_bias_cleanup_audit.md` — mark approved decisions and
  record final dependency checks.
- `reports/person4/four_bias_cleanup_plan.md` — record approval and actual
  completed file changes.

## Mixed generated datasets proposed for rebuilding

- `output/real_bias/bias_labels_all.csv`
- `output/real_bias/bias_labels_all.parquet`

These are derived mixed-target files, not raw datasets. Rebuild from retained
source observations with only the eight original-four label/intensity columns,
plus required identifiers, splits, raw measurements and provenance. Preserve
the existing participant splits; do not relabel unassessable anchoring or
framing participants. Confirm that the 462 assessable confirmation labels are
preserved and no feedback-defined target appears in predictive inputs.

## New files and outputs proposed

- `biasformer/bias_schema.py` — one canonical four-bias order and validation.
- `scripts/build_four_bias_dataset.py` — unified active original-four builder.
- `tests/test_four_bias_dataset.py` — dataset scope, provenance, masking,
  participant splits and leakage regression coverage.
- `reports/person4/four_bias_dataset_analysis.json` — actual rebuilt counts.
- `reports/person4/four_bias_real_data_evaluation.json` — any new four-output
  overconfidence baseline results, explicitly separate from historical runs.
- `reports/person4/four_bias_test_results.txt` — new complete-suite log,
  environment and exact command; preserve the existing logs.
- `reports/person4/historical_artifacts.md` — identify preserved historical
  checkpoints, mixed reports and logs as inactive evidence, not active scope.
- `reports/person4/artifacts/bias_head_four_bias_seed42.pt` — new four-output
  checkpoint from an actual masked overconfidence training run. Other outputs
  must be explicitly marked untrained; no confirmation predictive-training
  claim will be inferred from label-model fitting.
- `reports/person4/artifacts/four_bias_training_config.json` — exact new schema
  and training configuration.
- `output/real_bias/four_bias_training/config.json`
- `output/real_bias/four_bias_training/training_history.csv`
- `output/real_bias/four_bias_training/checkpoint_overconfidence_seed42.pt`
- `output/real_bias/four_bias_training/real_data_evaluation.json`
- `output/four_bias_cleanup_review.diff` — complete review diff after checks.

Test temporary files, Python caches and the existing workspace-local validation
environment are incidental local outputs, not tracked research changes.

## Explicitly preserved

No deletion or edit is proposed for `run_pipeline.py`, `requirements.txt`,
`.gitignore`, Git history, Person 1/2/3/5 implementation files, raw
`data/psych101/`, original experiment metadata, `data/external/`, shared
preprocessing, or `data/sample/synthetic_trials.csv`.

Preserve the four labeling functions, mathematical loss utilities, generic
metrics, confirmation features, real-data observations and source tables.
Preserve the exploratory anchoring bootstrap/reliability code and evidence
under the original `anchoring` ID, with no separate additional construct or
individual labels. Preserve unsupported `framing` and its synthetic demo.

Preserve existing valid training artifacts and evidence without altering
their numbers or pretending that a one-output checkpoint is a trained
four-output checkpoint. In particular, keep these unchanged:

- `reports/person4/artifacts/bias_head_overconfidence_seed42.pt`
- `reports/person4/artifacts/training_config.json`
- `reports/person4/artifacts/real_dataset_manifest.json`
- `reports/person4/real_data_evaluation.json`
- `reports/person4/training_history.csv`
- `reports/person4/three_bias_analysis.json`
- `reports/person4/test_results.txt`
- `reports/person4/registry_test_results.txt`
- `reports/person4/latest_test_results.txt`
- `reports/person4/synthetic_demo_report.json`
- `output/real_bias/training/` and the Jansen/confirmation/anchoring source
  tables.

`reports/person4/expanded_bias_analysis.json` is a mixed historical report.
Preserve it unchanged as inactive history rather than deleting its retained
original-four evidence or silently rewriting a historical result. New active
code, datasets, training and documentation will use the four-bias reports.
Historical logs, the audit and the historical-artifact index may name retired
biases solely to document prior work and its removal.

## Approval boundary

Await approval of this exact plan before editing existing implementation,
removing files or rebuilding mixed datasets. After approval, execute the
dependency-safe cleanup, run the complete Windows suite with requirements
installed, verify real-label preservation and checkpoint shapes, then show
the full diff. Do not commit or push without a subsequent instruction.
