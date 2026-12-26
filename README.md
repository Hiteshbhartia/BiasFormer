# BiasFormer

BiasFormer is a data-preparation and cognitive-bias modeling pipeline built on the **Psych-101** corpus (`marcelbinz/Psych-101`). It turns raw behavioral experiment transcripts into structured trial-level tables, ordered participant histories, participant-held-out splits, and scientifically grounded cognitive-bias targets for sequence modeling and representation learning.

The repository consists of two main components:
1. **Data Preparation Pipeline (`run_pipeline.py`)** — ingests raw Psych-101 transcripts, parses `<<choice>>` markers into structured trials, cleans malformed or short sessions, builds participant histories, and generates per-experiment participant-held-out `train` / `val` / `test` splits.
2. **Cognitive-Bias Module (`biasformer/`)** — implements the canonical **four-bias framework** (`anchoring`, `framing`, `confirmation`, `overconfidence`) with strict schema contracts, real-data and synthetic operationalizations, 0–4 ordinal intensity scales, leakage guards, masked PyTorch prediction heads/losses, and evaluation utilities.

---

## Repository Structure

```text
BiasFormer/
├── README.md
├── requirements.txt
├── run_pipeline.py                      # Raw Psych-101 → structured trials & participant-held-out splits
├── biasformer/
│   ├── __init__.py
│   ├── bias_schema.py                   # Immutable canonical 4-bias contract & validation
│   ├── bias_registry.py                 # Evidence levels, thresholds, forbidden inputs, feasibility metadata
│   ├── bias_labels.py                   # Operationalizations → binary labels + provenance
│   ├── bias_intensity.py                # Continuous measurements → 0–4 ordinal intensity targets
│   ├── bias_observations.py             # Wide/long observation table builders & schema helpers
│   ├── bias_heads.py                    # PyTorch classification, ordinal & regression heads (requires torch)
│   ├── bias_losses.py                   # Masked BCE, ordinal, MSE & MAE losses for NaN targets (requires torch)
│   ├── bias_metrics.py                  # sklearn/scipy classification & ordinal metrics (no torch required)
│   ├── training.py                      # Seeded train/val loop, early stopping, checkpoints (requires torch)
│   ├── confirmation_features.py         # Leakage-safe feature extraction for confirmation bias
│   ├── psych101_anchoring.py            # Exploratory population-level anchoring analysis (Zhu et al. 2020)
│   ├── psych101_confirmation.py         # Individual complete-feedback RL asymmetry labels (Garcia / Plonsky)
│   └── psych101_overconfidence.py       # Official-key-validated overconfidence labels (Jansen et al. 2021)
├── scripts/
│   ├── download_real_data.py            # Downloads Psych-101 + OSF files with SHA-256 verification
│   ├── audit_psych101.py                # Keyword screen across Psych-101 experiments
│   ├── build_real_bias_dataset.py       # Overconfidence labels, provenance, splits & leakage checks
│   ├── build_three_bias_dataset.py      # Anchoring, framing & confirmation evidence builder
│   ├── build_four_bias_dataset.py       # Unified canonical 4-bias dataset assembler (3,882 participants)
│   ├── build_expanded_bias_dataset.py   # Legacy alias forwarding to build_four_bias_dataset.py
│   ├── build_bias_labels.py             # Generic per-trial labeling pipeline
│   ├── train_real_bias.py               # Real-data baseline training with sample-size & leakage gates
│   ├── train_three_bias.py              # Separate optional confirmation predictive-training pipeline
│   ├── evaluate_bias.py                 # Standalone evaluation and reporting
│   └── run_bias_demo.py                 # End-to-end synthetic data demonstration
├── data/
│   ├── sample/
│   │   └── synthetic_trials.csv         # Clearly labeled synthetic demonstration data
│   ├── psych101/                        # Downloaded Psych-101 data (gitignored)
│   └── external/                        # Downloaded OSF files (gitignored)
├── docs/
│   └── person4_bias_module.md           # Full methodology, intensity scales, leakage rules & integration guide
├── reports/person4/                     # Audits, methodology, evaluation JSONs, test logs & artifacts
│   └── artifacts/                       # Saved baseline checkpoints & dataset manifests
├── tests/                               # Unit and integration test suite
└── output/                              # Pipeline outputs (gitignored; includes experiment_summary.csv)
```

---

## Setup & Dependencies

- **Python:** 3.10 or later
- **Core dependencies** (`numpy`, `pandas`, `scipy`, `scikit-learn`, `pyarrow`, `torch`, `pytest`):

```bash
python -m pip install -r requirements.txt
```

### Notes on Optional / Backend Packages
- **`pyarrow`**: Required for reading and writing `.parquet` files in `run_pipeline.py`, `scripts/build_bias_labels.py`, and `scripts/run_bias_demo.py`.
- **`torch`**: Required for `bias_heads.py`, `bias_losses.py`, `training.py`, and `scripts/train_real_bias.py` (CPU wheels are sufficient). The labeling, intensity, registry, and metric modules run without PyTorch.
- **`datasets`**: Required only for `run_pipeline.py` when loading `marcelbinz/Psych-101` directly from Hugging Face (`pip install datasets`).

---

## 1. Data Preparation Pipeline (`run_pipeline.py`)

`run_pipeline.py` loads `marcelbinz/Psych-101` from Hugging Face (or a local `.jsonl`, `.parquet`, or `.csv` file via `DATA_PATH`) and processes a curated set of seven experiments:
- `jansen2021dunningkruger/exp1.csv`
- `peterson2021using/exp1.csv`
- `wulff2018description/exp1.csv`
- `wulff2018sampling/exp1.csv`
- `frey2017risk/exp1.csv`
- `frey2017cct/exp1.csv`
- `ruggeri2022globalizability/exp1.csv`

Run the pipeline:

```bash
python run_pipeline.py
```

### Outputs
- `output/experiment_summary.csv` — participant counts per experiment across Psych-101
- `output/trials_structured.parquet` — cleaned, trial-level table
- `output/participant_histories.jsonl` — ordered per-participant trial sequences
- `output/train.{csv,parquet}`, `output/val.{csv,parquet}`, `output/test.{csv,parquet}` — 80/10/10 participant-held-out splits within each experiment

**Recorded full run stats:**
- **Train:** 2,386,547 trials (14,986 participants)
- **Validation:** 305,641 trials (3,353 participants)
- **Test:** 299,266 trials (3,312 participants)

---

## 2. Four-Bias Framework (`biasformer/`)

The bias module enforces an immutable canonical target order defined in `biasformer/bias_schema.py`:

```text
anchoring  |  framing  |  confirmation  |  overconfidence
```

### Real-Data Evidence & Assessability

| Bias | Real-Data Level | Evidence & Limitations | Released Participant Labels | Training Status |
|---|---|---|---:|---|
| **Anchoring** | `population_only` | Exploratory association in Zhu et al. (2020) `exp1`/`exp2` (128 participants, 19,740 responses). Lag-1 vs. lag-2 placebo difference `0.0145` (95% CI `[-0.0127, 0.0426]`, `p=0.156`); split-half Spearman-Brown `-0.044` (< `0.5`). | `0` | `not_trained` |
| **Framing** | `unsupported` | No equivalent-outcome gain/loss manipulation identified in Psych-101. Synthetic demonstration kept separate. | `0` | `not_trained` |
| **Confirmation** | `individual` | Complete-feedback learning-rate asymmetry $A = (\alpha_{\text{CON}} - \alpha_{\text{DIS}}) / (\alpha_{\text{CON}} + \alpha_{\text{DIS}})$ with MAP $\kappa$ perseveration in Garcia `exp1`–`exp4` and Plonsky `exp1` (≥40 feedback trials, LR test $p < .05$). | `462` (of 562) | `not_trained` |
| **Overconfidence** | `individual` | Jansen et al. (2021) `exp1`: post-test estimated score minus official answer-key score, normalized by 20 (verified against all 3,515 official source rows). | `3,192` | `trained_placeholder_baseline` |

### Key Design Principles
- **Unassessable ≠ Negative:** Unassessable labels and intensities remain `NaN`. `MaskedBCEWithLogitsLoss`, `MaskedOrdinalLoss`, `MaskedMSELoss`, and `MaskedMAELoss` ignore `NaN` positions via boolean masks so they never contribute gradients.
- **0–4 Ordinal Intensity Scale:** `0` (none), `1` (weak), `2` (moderate), `3` (strong), `4` (very strong), with fixed a priori cut points per construct. Metrics are always reported per bias and never pooled across constructs.
- **Strict Leakage Prevention:** Target/evidence tables are never fed to encoders. Overconfidence inputs are restricted to the 20 grammar answers (excluding pre/post self-reports and scores); confirmation inputs exclude feedback trials and fitted parameters; feature imputation and standardization are fitted on training folds only.
- **Dataset Shape:** The unified four-bias dataset contains **3,882 participant rows** across 8 target columns (`bias_<name>`, `bias_<name>_intensity`) and **3,886 long observations** (including 4 audit-only framing rows with participant ID `*` excluded from training).

### Baseline Results (Seed 42)
A placeholder MLP encoder trained on the 20 grammar answers for **overconfidence** (`reports/person4/artifacts/bias_head_four_bias_seed42.pt`, `reports/person4/four_bias_real_data_evaluation.json`):
- **Test set (`n = 320`):** AUROC `0.721`, F1 `0.712`, Accuracy `0.656`, Balanced Accuracy `0.677`, Intensity QWK `0.436`, Intensity MAE `1.097`
- Other three output slots remain untrained in this baseline run.

---

## Reproducing the Bias Pipeline & Tests

### Synthetic Demo (No external data download required)

```bash
python scripts/build_bias_labels.py --synthetic
python scripts/run_bias_demo.py
```

### Real-Data Pipeline & Baseline Training

```bash
python scripts/download_real_data.py
python scripts/build_real_bias_dataset.py
python scripts/build_three_bias_dataset.py --workers 8
python scripts/build_four_bias_dataset.py
python scripts/train_real_bias.py --seeds 42
```

### Running the Test Suite

```bash
python -m pytest tests/ -v -rs -p no:cacheprovider --basetemp output/pytest_four_bias_final
```

Recorded suite result (`reports/person4/four_bias_test_results.txt`): **233 passed, 0 skipped**.

---

## Encoder & Multi-Task Integration

`BiasHead` in `biasformer/bias_heads.py` is encoder-agnostic and accepts any pooled `(batch, hidden_dim)` tensor (e.g., from a shared **ModernBERT** encoder) alongside a feedback/RL head:

```python
from biasformer.bias_heads import BiasHead
from biasformer.bias_schema import BIAS_NAMES
from biasformer.training import make_target_tensors

head = BiasHead(hidden_dim=768, bias_names=list(BIAS_NAMES))
outputs = head(pooled_encoder_output)       # cls_logits (B, 4), int_logits (B, 4, 4)
losses = head.compute_loss(
    outputs,
    make_target_tensors(y_cls, y_int),
)
predictions = head.predict(pooled_encoder_output)
```

For full methodology, intensity cut points, leakage rules, and integration details, see [`docs/person4_bias_module.md`](docs/person4_bias_module.md).

---

## License

Intended for research and academic use.
