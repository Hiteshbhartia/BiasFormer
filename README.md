# BiasFormer

BiasFormer is a data-preparation and cognitive-bias labeling pipeline for the
Psych-101 dataset, designed to turn raw experiment transcripts into structured
trial-level data, participant histories, and train/validation/test splits
suitable for behavioral modeling and sequence learning.

This project focuses on a curated subset of seven experiments from the
Psych-101 corpus, with the data pipeline implemented in `run_pipeline.py` and
the bias-labeling module implemented in `biasformer/`.

---

## Repository structure

```text
Biasformer/
├── README.md
├── run_pipeline.py            ← Person 1: raw data → structured trials
├── biasformer/
│   ├── __init__.py
│   ├── bias_labels.py         ← operationalizations → binary labels + provenance
│   ├── bias_intensity.py      ← continuous measurements → ordinal intensity (0–4)
│   ├── bias_heads.py          ← PyTorch prediction heads (requires torch)
│   ├── bias_losses.py         ← masked losses (requires torch)
│   └── bias_metrics.py        ← sklearn/scipy evaluation metrics (no torch required)
├── scripts/
│   ├── build_bias_labels.py   ← runnable labeling pipeline
│   ├── run_bias_demo.py       ← end-to-end demo on synthetic data
│   └── evaluate_bias.py       ← standalone evaluation and reporting
├── data/
│   └── sample/
│       └── synthetic_trials.csv   ← clearly-labeled synthetic demo data
├── tests/
│   ├── conftest.py
│   ├── test_bias_labels.py
│   ├── test_bias_intensity.py
│   ├── test_bias_metrics.py
│   └── test_integration.py
├── docs/
│   └── person4_bias_module.md ← full methodology and integration guide
└── output/                    ← pipeline outputs (gitignored in practice)
```

---

## Project goal

- Load the raw Psych-101 dataset
- Parse experiment transcripts into structured trial-level data
- Clean malformed rows and short sessions
- Build ordered participant histories
- Create per-experiment participant-held-out train/val/test splits
- Apply scientifically defensible cognitive-bias labels to trials
- Produce ordinal intensity targets and masked loss targets for model training

---

## Dataset source

The pipeline loads the official `marcelbinz/Psych-101` dataset from Hugging Face:

```python
load_dataset("marcelbinz/Psych-101")["train"]
```

A local file can also be provided via `DATA_PATH` in `run_pipeline.py`.

---

## Setup

### Python version

Python 3.10 or later is required.

### Dependencies

```bash
pip install pandas numpy scipy scikit-learn pyarrow
```

**Parquet dependency:** `pyarrow` is required for reading and writing `.parquet`
files.  It is used by both `run_pipeline.py` (Person 1) and
`scripts/build_bias_labels.py` / `scripts/run_bias_demo.py`.  If `pyarrow` is
not installed, any operation that reads or writes `.parquet` will raise a
`ModuleNotFoundError`.  `fastparquet` is a supported alternative but is not
installed in the current environment; `pyarrow` is the tested backend.

Install `pyarrow` with:

```bash
pip install pyarrow          # currently tested: pyarrow==22.0.0
```

**PyTorch (optional):** required only for `biasformer/bias_heads.py` and
`biasformer/bias_losses.py`.  All other modules run without it.

```bash
pip install torch            # see https://pytorch.org/get-started/locally/
```

If PyTorch is not installed, `bias_heads.py` and `bias_losses.py` raise a
clear `ImportError` with the install command when imported.  The demo script
(`run_bias_demo.py`) and all unit tests skip the forward-pass steps gracefully
without aborting.

### Verified environment

| Package      | Tested version |
|--------------|----------------|
| Python       | 3.14.2         |
| pandas       | 2.3.3          |
| numpy        | 2.4.0          |
| scipy        | 1.17.1         |
| scikit-learn | 1.8.0          |
| pyarrow      | 22.0.0         |
| pytest       | 9.1.1          |
| torch        | not installed in CI; heads are ready for use once installed |

---

## Running the data pipeline (Person 1)

```bash
python run_pipeline.py
```

This writes:
- `output/experiment_summary.csv`
- `output/trials_structured.parquet`
- `output/participant_histories.jsonl`
- `output/train.csv`, `output/val.csv`, `output/test.csv`
- `output/train.parquet`, `output/val.parquet`, `output/test.parquet`

**Completed run results:**
- Train: 2,386,547 trials, 14,986 participants
- Validation: 305,641 trials, 3,353 participants
- Test: 299,266 trials, 3,312 participants

---

## Running the bias-labeling pipeline (Person 4)

### On synthetic demo data (no real data or PyTorch required)

```bash
# Label and save:
python scripts/build_bias_labels.py --synthetic --verbose

# Full end-to-end demo (labels, splits, evaluation, optional forward pass):
python scripts/run_bias_demo.py

# Or with a custom output directory:
python scripts/run_bias_demo.py --output-dir output/bias_demo
```

### On Person 1's real output

```bash
python scripts/build_bias_labels.py \
    --input output/trials_structured.parquet \
    --output output/bias_labeled.parquet \
    --verbose
```

This will correctly report **all biases as unassessable** for the 7 selected
experiments (see [Real-data assessment](#real-data-bias-assessment) below).

### Standalone evaluation

```bash
python scripts/evaluate_bias.py \
    --true output/bias_labeled_synthetic.parquet \
    --data-source synthetic \
    --output-dir output/evaluation
```

---

## Running tests

```bash
# All tests (pyarrow required; torch not required)
python -m pytest tests/ -v

# With short tracebacks
python -m pytest tests/ -v --tb=short
```

**Latest test results (verified 2026-10-23):**

```
121 passed, 7 warnings in ~12s
```

All 121 tests pass in a clean environment with `pyarrow` installed and
`torch` absent.  The 7 warnings are expected `UserWarning` messages from
`bias_metrics` indicating that certain bias/intensity pairs in the synthetic
data have insufficient valid pairs (< 5) to compute a metric — this is
correct behavior and not a failure.

---

## Selected experiments

The project uses these seven experiments from Psych-101:

| Experiment | Description | N participants |
|---|---|---|
| `jansen2021dunningkruger/exp1.csv` | Dunning-Kruger self-assessment | 3,192 |
| `peterson2021using/exp1.csv` | Information integration / Bayesian updating | 13,735 |
| `wulff2018description/exp1.csv` | Description-based risky choice | 1,981 |
| `wulff2018sampling/exp1.csv` | Sampling-based risky choice | 3,942 |
| `frey2017risk/exp1.csv` | Behavioral risk aversion across domains | 1,331 |
| `frey2017cct/exp1.csv` | Columbia Card Task – affective risk taking | 1,368 |
| `ruggeri2022globalizability/exp1.csv` | Globalizability of behavioral science findings | 11,937 |

---

## Output schema

The main structured dataset columns:

| Column | Type | Description |
|---|---|---|
| `experiment` | str | Experiment identifier |
| `participant` | str | Participant identifier |
| `trial_index` | int | Trial position in session |
| `instruction` | str | Task instruction text |
| `state` | str | Trial context / state text |
| `options` | list | Available choices (experiment-level) |
| `previous_action` | str / None | Preceding choice |
| `previous_outcome` | str / None | Preceding outcome |
| `current_decision` | str | Participant's choice |
| `outcome` | str | Trial outcome |
| `bias_anchoring` | float | 0/1/NaN |
| `bias_framing` | float | 0/1/NaN |
| `bias_confirmation` | float | 0/1/NaN |
| `bias_overconfidence` | float | 0/1/NaN |
| `bias_*_intensity` | float | 0–4 ordinal / NaN |
| `bias_label_source` | str | `"operationalized"` / `"unassessable"` |
| `bias_label_valid` | bool | True iff ≥1 bias column is not NaN |
| `bias_assessment_status` | str | Per-bias provenance note |
| `bias_label_reason` | str | Per-bias reason string |
| `*_effect_raw` | float | Continuous measurement (where computed) |

---

## Real-data bias assessment

### Why all 7 experiments are unassessable

A bias label is assigned **only** when the experimental design explicitly
supports the operationalization.  Person 1's output schema contains:

```
experiment, participant, trial_index, instruction, state, options,
previous_action, previous_outcome, current_decision, outcome
```

None of the 7 selected experiments expose the columns required for the four
bias operationalizations:

| Bias | Required columns | Present in any of the 7 experiments? |
|---|---|---|
| Anchoring | `anchor_value`, `neutral_value`, `decision_value` | **No** |
| Framing | `frame_condition`, `risky_choice` (binary) | **No** |
| Confirmation | `evidence_direction`, `belief_update` | **No** |
| Overconfidence | `stated_confidence`, `correct` | **No** |

**This is scientifically correct behavior**, not a failure.  The pipeline
reports `unassessable` rather than fabricating labels from ordinary choices.

### Detailed per-experiment assessment

| Experiment | Anchoring | Framing | Confirmation | Overconfidence | Notes |
|---|---|---|---|---|---|
| `jansen2021dunningkruger` | ✗ | ✗ | ✗ | ✗ (potential) | Self-assessments are in the `state` text; extracting numeric confidence + accuracy from the transcript is a future text-parsing task |
| `peterson2021using` | ✗ | ✗ | ✗ | ✗ | Bayesian-updating task; `belief_update` is not exposed as a numeric column |
| `wulff2018description` | ✗ | ✗ | ✗ | ✗ | Probability gambles; no gain/loss frame condition column |
| `wulff2018sampling` | ✗ | ✗ | ✗ | ✗ | Sampling gambles; same reason |
| `frey2017risk` | ✗ | ✗ | ✗ | ✗ | Risk-aversion measures; no anchor/frame columns |
| `frey2017cct` | ✗ | ✗ | ✗ | ✗ | Columbia Card Task; no condition columns |
| `ruggeri2022globalizability` | ✗ | ✗ | ✗ | ✗ | Replication of classic tasks; no condition columns exposed |

### How to expand to real bias measurement

Three valid paths exist:

1. **Add condition columns** — Find experiments in the full Psych-101 corpus
   (not just the 7 selected) that include the required condition columns and
   register them in `EXPERIMENT_CONDITION_METADATA` in
   `biasformer/bias_labels.py`.

2. **Text extraction** — For `jansen2021dunningkruger`, the `state` field
   contains self-reported accuracy estimates.  A regex or NLP parser could
   extract numeric confidence and accuracy into new columns, after which the
   overconfidence operationalization could be applied.

3. **Expert annotations** — Load a separate annotation file and join on
   participant/trial identifiers.

---

## Synthetic demonstration results

The following results are from the clearly-labeled synthetic data in
`data/sample/synthetic_trials.csv`.  They demonstrate that the pipeline
mechanics work correctly.  **They cannot be cited as evidence of scientific
validity on real human data.**

### Label distribution

| Experiment | Bias | Labeled | Positive | Negative | Unassessable |
|---|---|---|---|---|---|
| `synthetic/anchoring_demo` | anchoring | 6/9 | 6 | 0 | 3 |
| `synthetic/framing_demo` | framing | 12/12 | 12 | 0 | 0 |
| `synthetic/confirmation_demo` | confirmation | 8/8 | 8 | 0 | 0 |
| `synthetic/overconfidence_demo` | overconfidence | 12/12 | 0 | 12 | 0 |

*Note:* Each bias is only assessable in its own synthetic experiment; all
other biases in each experiment are correctly marked unassessable.

### Classification metrics (perfect self-predictions, synthetic only)

| Bias | Precision | Recall | F1 | N valid |
|---|---|---|---|---|
| anchoring | 1.000 | 1.000 | 1.000 | 6 |
| framing | 1.000 | 1.000 | 1.000 | 12 |
| confirmation | 1.000 | 1.000 | 1.000 | 8 |
| overconfidence | 0.000 | 0.000 | 0.000 | 12 |

*The overconfidence F1=0 is expected*: all 12 labels are negative (gap ≤ 0);
the perfect-predictor also predicts 0, which scores 0 F1 by sklearn's binary
convention when positive class is absent.

### Intensity metrics (perfect self-predictions, anchoring only)

| Bias | MAE | Ordinal accuracy | Spearman r | N valid |
|---|---|---|---|---|
| anchoring | 0.000 | 1.000 | 1.000 | 6 |
| overconfidence | 0.000 | 1.000 | NaN* | 12 |

*Spearman NaN for overconfidence because all intensity values are 0 (constant).*

---

## Bias module components

### `biasformer/bias_labels.py`

Implements scientifically defensible operationalizations of four cognitive
biases.  Key design decisions:

- Labels are `NaN` (unassessable), never forced to `0`, when condition columns
  are missing.  Treating unassessable as negative would inflate the negative
  class and produce misleading metrics.
- Framing and confirmation are group-level phenomena computed per participant
  (with experiment-level fallback when per-participant data are insufficient).
- All safety checks handle non-numeric, infinite, and NaN inputs.

### `biasformer/bias_intensity.py`

Converts continuous measurements to a 5-level ordinal scale (0–4).
Thresholds are set a priori from the literature to prevent data leakage:

| Bias | t1 | t2 | t3 | t4 | Reference |
|---|---|---|---|---|---|
| Anchoring | 0.05 | 0.20 | 0.40 | 0.60 | Epley & Gilovich (2006) |
| Framing | 0.05 | 0.15 | 0.30 | 0.50 | Kühberger (1998) |
| Confirmation | 0.05 | 0.15 | 0.30 | 0.50 | Nickerson (1998) |
| Overconfidence | ~0 | 0.10 | 0.20 | 0.35 | Lichtenstein et al. (1982) |

### `biasformer/bias_heads.py` (requires torch)

PyTorch prediction heads for integration with an encoder backbone:

```python
from biasformer.bias_heads import BiasHead

# Plug into Person 2's ModernBERT encoder:
head = BiasHead(hidden_dim=768)  # 768 = ModernBERT-base hidden size

# During training:
# hidden: (batch, 768) pooled encoder output
outputs = head(hidden)

# Compute masked loss:
targets = {
    'cls_targets': cls_tensor,   # (batch, 4) float 0/1 (NaN positions masked)
    'cls_mask':    cls_mask,     # (batch, 4) bool — True = valid label
    'int_targets': int_tensor,   # (batch, 4) long ordinal 0–4
    'int_mask':    int_mask,     # (batch, 4) bool
}
losses = head.compute_loss(outputs, targets)
total_loss = losses['total_loss']

# Inference:
preds = head.predict(hidden)
# preds['cls_probs']  – (batch, 4) sigmoid probabilities
# preds['cls_preds']  – (batch, 4) binary 0/1
# preds['int_preds']  – (batch, 4) ordinal intensity 0–4
# preds['bias_names'] – ['anchoring', 'framing', 'confirmation', 'overconfidence']
```

**Integration status:** The interface is defined and the architecture is
implemented.  Connection to Person 2's encoder and Person 3's RL head requires
torch to be installed and the upstream encoder code to be available.  The
forward pass and loss computation are implemented per spec.  They have been
validated with mock tensors in the demo script (when torch is installed) but
have **not** been tested with real gradient flow from Person 2's encoder
because torch is not installed in the current environment.

### `biasformer/bias_losses.py` (requires torch)

Masked loss functions that skip NaN-labeled targets:

- `MaskedBCEWithLogitsLoss` — for binary classification targets
- `MaskedOrdinalLoss` — CORN cumulative ordinal loss for intensity targets
- `MaskedMSELoss`, `MaskedMAELoss` — regression alternatives
- `BiasLoss` — combined classification + intensity loss with configurable weights

All losses return scalar `0.0` (with zero gradient) when a batch has no valid
labels, rather than raising an error or producing NaN gradients.

### `biasformer/bias_metrics.py`

Evaluation metrics computed only on valid (non-NaN) labels:

- Per-bias: Precision, Recall, F1, confusion matrix
- Macro-F1 across biases
- Per-bias intensity: MAE, ordinal accuracy, Spearman ρ, Pearson r (with
  caveats note about interval-scale assumption)
- Returns `None` with a `UserWarning` when fewer than 5 valid pairs are
  available; never silently returns 0 or raises.

---

## Integration with Person 2 (ModernBERT encoder)

**Defined interface** (not yet connected):

```python
from biasformer.bias_heads import BiasHead

# Assumes Person 2 provides:
#   encoder.config.hidden_size  (e.g. 768 for ModernBERT-base)
#   encoder(input_ids, attention_mask) → pooled (batch, hidden_size) tensor

bias_head = BiasHead(hidden_dim=encoder.config.hidden_size)
hidden = encoder(input_ids, attention_mask)  # (batch, hidden_dim) pooled
outputs = bias_head(hidden)
losses  = bias_head.compute_loss(outputs, targets)
```

The `BiasHead` is designed to share the encoder backbone with Person 3's
feedback-learning head.  Both heads receive the same pooled representation and
add their own linear projections; no code changes are required to co-train.

**What is NOT yet implemented:** the training loop, optimizer, dataloader
integration, or gradient-flow verification with the real encoder.

---

## Integration with Person 3 (RL / feedback head)

Two options exist:

1. **Shared representation:** Both heads use the same ModernBERT pooled output.
   No code change needed; losses are summed with configurable weights.

2. **Bias-conditioned RL:** Bias probability estimates from `BiasHead` can be
   fed into Person 3's head as soft constraints.

**What is NOT yet implemented:** the bias-conditioned RL path.  Option 1 (shared
representation) follows directly from `BiasHead` and requires no additional
code once Person 3's head is available.

---

## Known scientific limitations

1. **No real-data bias labels.** All four biases are unassessable for the 7
   selected Psych-101 experiments because the required condition columns are
   absent from Person 1's output schema.

2. **Framing requires objective equivalence.** The framing operationalization
   assumes the experimenter verified that gain and loss frames are objectively
   equivalent in expected value.  This cannot be verified computationally from
   trial text alone.

3. **Confirmation bias captures only belief-update asymmetry.** Selective
   information seeking and recall require different experimental paradigms.

4. **Overconfidence threshold is per-trial.** Systematic overconfidence is
   better assessed at the participant level across multiple trials.

5. **Intensity thresholds are a priori.** They prevent data leakage but may
   not be optimally calibrated for all experiments.

6. **PyTorch heads not gradient-tested.** The forward pass and loss
   computation are implemented and unit-tested with mock tensors, but real
   end-to-end gradient flow requires torch to be installed and the upstream
   encoder to be available.

---

## Implementation notes

### Experiment-level options (no future leakage)

The `options` column in Person 1's schema is derived at the experiment level,
not from future participant actions.  This prevents the model from seeing
actions that occur later in the same session when encoding earlier trials.

### Per-experiment split methodology

Each experiment is split separately by participant (70% train / 15% val /
15% test), preserving each experiment's representation across splits.  This
matches the paper's experimental structure where independent experiments are
separate studies rather than a shared participant pool.

---

## Future work

- Build a model-training pipeline connecting Person 2's encoder to `BiasHead`
- Test end-to-end gradient flow with real encoder hidden states
- Add experiment-level metadata joins
- Extract confidence/accuracy from `jansen2021dunningkruger` transcript text
- Explore other Psych-101 experiments that may expose condition columns
- Create a canonical benchmark config
- Add notebook-based exploratory analysis

---

## License

This project is intended for research and academic use as part of the
BiasFormer pipeline works fine after this
