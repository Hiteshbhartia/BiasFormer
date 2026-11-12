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
│   ├── bias_metrics.py        ← sklearn/scipy evaluation metrics (no torch required)
│   ├── bias_registry.py       ← bias library: status, measurement, 0–4 meaning, forbidden inputs, feasibility matrix
│   ├── psych101_overconfidence.py ← REAL overconfidence labels (Jansen et al. 2021)
│   ├── psych101_asymmetric_learning.py ← REAL optimism labels (Lefebvre et al. 2017; RL fit)
│   ├── psych101_conjunction.py ← REAL conjunction/disjunction-fallacy labels (Zhu et al. 2020)
│   ├── psych101_recency.py    ← recency in decisions from experience (population level only)
│   └── training.py            ← seeding, masked targets, train/val loop, checkpoints (torch)
├── scripts/
│   ├── build_bias_labels.py   ← generic per-trial labeling pipeline
│   ├── run_bias_demo.py       ← end-to-end demo on synthetic data
│   ├── evaluate_bias.py       ← standalone evaluation and reporting
│   ├── download_real_data.py  ← Psych-101 + OSF files, SHA-256 verified
│   ├── audit_psych101.py      ← keyword screen of all Psych-101 experiments
│   ├── build_real_bias_dataset.py ← overconfidence labels, provenance, splits, leakage check
│   ├── build_expanded_bias_dataset.py ← optimism, conjunction, recency + combined label table
│   └── train_real_bias.py     ← bias-specific real-data baselines (with sample-size/leakage gates)
├── data/
│   ├── sample/
│   │   └── synthetic_trials.csv   ← clearly-labeled synthetic demo data
│   ├── psych101/              ← downloaded Psych-101 (gitignored)
│   └── external/              ← downloaded OSF files (gitignored)
├── tests/                     ← 216 tests (see "Running tests")
├── docs/
│   └── person4_bias_module.md ← full methodology and integration guide
├── reports/person4/           ← Person 4 audit, methodology, results, test log
└── output/                    ← pipeline outputs (gitignored)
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
python -m pip install -r requirements.txt   # pandas, numpy, scipy, scikit-learn, pyarrow, torch, pytest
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

**PyTorch** is required for `bias_heads.py`, `bias_losses.py`, `training.py`
and the real-data training script (CPU wheels are sufficient).  The
labeling, intensity and metric modules run without it; without torch the
torch-dependent tests are skipped and the demo skips its forward pass.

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
| torch        | 2.14.1+cpu     |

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

This generic per-trial path correctly reports **all biases as unassessable**
for Person 1's per-trial rows. Real overconfidence labels come from the
participant-level pipeline below.

### On real Psych-101 data (participant-level labels)

```bash
python scripts/download_real_data.py          # Psych-101 (859 MB) + OSF files, SHA-256 verified
python scripts/build_real_bias_dataset.py     # overconfidence -> output/real_bias/
python scripts/build_expanded_bias_dataset.py # optimism, conjunction fallacy, recency, combined table (~6 min)
python scripts/train_real_bias.py             # bias-specific baselines -> output/real_bias/training/ (~1 min)
```

The combined label table `output/real_bias/bias_labels_all.parquet` has one
row per participant, with `bias_<b>` / `bias_<b>_intensity` for all six
`EXTENDED_BIAS_NAMES` (NaN = not measured / unassessable) and Person 1's
`split`.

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

**Latest test results (verified 2026-11-12, `python -m pytest tests/ -q`):**

```
216 passed, 7 warnings in ~15s
```

Full log: `reports/person4/test_results.txt` (torch 2.14.1+cpu installed).
The 7 warnings are expected `UserWarning` messages from
`bias_metrics` indicating that certain bias/intensity pairs in the synthetic
data have insufficient valid pairs (< 5) to compute a metric — this is
correct behavior and not a failure.

---

## Selected experiments

The project uses these seven experiments from Psych-101:

| Experiment | Description | N participants |
|---|---|---|
| `jansen2021dunningkruger/exp1.csv` | Grammar test with pre/post self-assessment (Dunning-Kruger) | 3,192 |
| `peterson2021using/exp1.csv` | choices13k risky choice (with/without feedback) | 13,735 |
| `wulff2018description/exp1.csv` | Description-based risky choice | 1,981 |
| `wulff2018sampling/exp1.csv` | Sampling-based risky choice | 3,942 |
| `frey2017risk/exp1.csv` | Balloon Analogue Risk Task | 1,331 |
| `frey2017cct/exp1.csv` | Columbia Card Task – affective risk taking | 1,368 |
| `ruggeri2022globalizability/exp1.csv` | Intertemporal choice (temporal discounting) | 11,937 |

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

Nineteen candidate biases were assessed against all 76 experiment files in
the public Psych-101 `prompts_training.jsonl`
(`reports/person4/bias_feasibility_matrix.csv`). A bias gets real labels only
when the design supports the construct **and** the participant-level measure
is reliable.

| Bias | Status | Experiment(s) | Labeled | Validity / reliability |
|---|---|---|---|---|
| **Overconfidence** | real | jansen2021dunningkruger | 3,192 | Official answer key reproduces authors' scores 3,515/3,515; Dunning–Kruger pattern reproduced |
| **Optimism** (α+ > α−) | real | lefebvre2017behavioural exp1+2 | 65 / 77 | RL fit with perseveration; parameter recovery r = 0.86 |
| **Conjunction/disjunction fallacy** | real | zhu2020bayesian exp1+2 | 128 | Repetition reliability 0.82 |
| Recency | population only | wulff2018sampling | – | P(follow late samples) = 0.583 [0.574, 0.592]; individual reliability ≤ 0.33, so no labels |
| Anchoring, framing, confirmation | synthetic only | – | – | No real design (framing look-alikes in ruggeri2022 are deterministic artifacts) |
| Loss/ambiguity aversion, status quo, sunk cost, hindsight, availability, bandwagon, base-rate neglect, endowment, planning fallacy, choice-supportive | rejected | – | – | Required manipulation absent or not identifiable per participant |

Methods and evidence: `reports/person4/expanded_bias_methodology.md`.
Overconfidence audit: `reports/person4/real_dataset_audit.md`.

### Real-data baselines (actually trained, 2026-11-12)

Training runs only when a bias has at least 100 labeled participants in both
the validation and the test split **and** a non-leaky input exists.

- **Overconfidence** qualifies. The input is the 20 grammar answers;
  self-reports are excluded. The encoder is a small MLP placeholder,
  **not** ModernBERT. Split: 2,553 / 319 / 320 participants.
- **Optimism** (val 6 / test 9) and **conjunction fallacy** (12 / 14) are
  not trained. Their labels are also functions of the whole transcript.

Overconfidence test set:

| Predictor | AUROC | Balanced acc. | Intensity QWK | Intensity MAE |
|---|---|---|---|---|
| Majority class / mode | 0.500 | 0.500 | 0.000 | 1.778 |
| Logistic regression (same features) | 0.708 | 0.594 | 0.424 | 1.200 |
| MLP + BiasHead (5 seeds, mean ± sd) | 0.719 ± 0.003 | 0.666 ± 0.009 | 0.440 ± 0.010 | 1.088 ± 0.012 |

Details and caveats: `reports/person4/results_summary.md` and
`reports/person4/person4_final_implementation_report.md`.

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

### Metrics in the demo

The demo's evaluation step scores a **simulated** predictor, not a trained
model: labels are flipped with probability 0.2 and intensities get ±1 noise
(seed 42). The resulting numbers (e.g. macro-F1 0.727) only show that the
metric code runs; see `reports/person4/synthetic_demo_report.json`.
Overconfidence F1 = 0 there because all 12 synthetic overconfidence labels
are negative.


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

# Plug into Person 2's ModernBERT encoder (768 = ModernBERT-base hidden size).
# Default: the original four biases. For all six bias outputs use:
#   from biasformer.bias_registry import EXTENDED_BIAS_NAMES
#   head = BiasHead(hidden_dim=768, bias_names=EXTENDED_BIAS_NAMES)   # K = 6 outputs
head = BiasHead(hidden_dim=768)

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

Shapes for K bias outputs are documented in the `bias_heads.py` header
(`cls_logits (B, K)`, `int_logits (B, K, 4)`, `int_preds (B, K)`). Full
Person 5 interface: `reports/person4/person4_final_implementation_report.md` §4.

**Integration status:** The heads are unit-tested (shapes, masking, zero
gradient for unassessable targets, device handling) and were trained on real
overconfidence labels with a placeholder MLP encoder
(`scripts/train_real_bias.py`).  They have **not** been connected to Person
2's ModernBERT encoder; that is Person 5's integration step.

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

**Implemented:** `biasformer/training.py` (seeded training/validation loop,
early stopping, checkpoints) for any encoder returning `(batch, hidden_dim)`.
**Not implemented (Person 5):** joint training with ModernBERT and the
feedback head.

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

1. **Real-data labels exist for three biases**: overconfidence (3,192
   participants), optimism (65) and the conjunction fallacy (128), each in a
   different experiment, so no participant has labels for two biases.
   Anchoring, framing and confirmation are validated on synthetic data only.
   Optimism and conjunction samples are too small to train or evaluate
   held-out models.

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

6. **Heads trained on real labels only with a placeholder MLP encoder.**
   Gradient flow, masking and training are tested and were run on real
   labels, but not yet with Person 2's ModernBERT encoder (Person 5's
   integration).

---

## Implementation notes

### Experiment-level options (no future leakage)

The `options` column in Person 1's schema is derived at the experiment level,
not from future participant actions.  This prevents the model from seeing
actions that occur later in the same session when encoding earlier trials.

### Per-experiment split methodology

Each experiment is split separately by participant (`run_pipeline.py`
constants: 80% train / 10% val / 10% test, seed 42), preserving each experiment's representation across splits.  This
matches the paper's experimental structure where independent experiments are
separate studies rather than a shared participant pool.

---

## Future work

- Connect Person 2's encoder to `BiasHead` (Person 5 integration; interface in
  `reports/person4/person4_implementation_report.md` §6)
- Real-data sources for anchoring, framing and confirmation (not in Psych-101)
- Create a canonical benchmark config
- Add notebook-based exploratory analysis

---

## License

This project is intended for research and academic use as part of the
BiasFormer pipeline works fine after this
