# Person 4 Bias Module — Methodology, Usage, and Integration Guide

## Overview

This document describes the cognitive-bias components contributed by Person 4
to the BiasFormer project. The module implements scientifically defensible
operationalizations of four cognitive biases, ordinal intensity targets,
PyTorch prediction heads, masked losses, and evaluation metrics.

---

## 1. Scientific Design Principles

### 1.1 What counts as a bias label

**A bias label is assigned ONLY when the experimental design explicitly supports
the operationalization.** An unusual, surprising, or suboptimal choice is NOT
evidence of a bias without the required comparison conditions.

| Bias | Required conditions |
|---|---|
| Anchoring | A controlled anchor condition AND a neutral or baseline condition |
| Framing effect | An equivalent decision presented in both gain and loss frames |
| Confirmation | Trials with both supporting and contradicting evidence for a prior belief |
| Overconfidence | Both stated confidence and empirical accuracy for the same decisions |

When conditions are unavailable, the label is `NaN` (unassessable), NOT `0`
(absent). Treating unassessable as absent would artificially inflate the
negative class and produce misleading performance metrics.

### 1.2 Label provenance

Every labeled row carries provenance columns:

| Column | Meaning |
|---|---|
| `bias_label_source` | `"controlled_experiment"`, `"annotation"`, `"operationalized"`, or `"unassessable"` |
| `bias_label_valid` | `True` iff at least one bias column is not NaN |
| `bias_assessment_status` | Human-readable summary of which biases were assessed |
| `bias_label_reason` | Per-row reason string from each operationalization |

---

## 2. Bias Operationalizations

### 2.1 Anchoring bias

**What it is:** Decisions are shifted toward an initial reference value (anchor)
even when the anchor is arbitrary.

**Operationalization:**
```
anchoring_effect = |D_anchor − D_neutral| / (|A − D_neutral| + ε)
```

where:
- `D_anchor` = participant decision in the anchor condition
- `D_neutral` = participant (or population) decision in the neutral condition
- `A` = the anchor value
- `ε = 1e-9` to prevent division by zero

**Label rule:** `bias_anchoring = 1` if `anchoring_effect ≥ threshold` (default 0.10)

**Requirements:** Columns `anchor_value`, `neutral_value`, `decision_value`
must exist. Missing or non-numeric values → `NaN`.

**Key safety checks:**
- Zero denominator (anchor ≈ neutral) returns `None` (not zero, to avoid false negatives)
- Non-finite anchor/neutral/decision → `None`

### 2.2 Framing effect

**What it is:** Identical decisions in terms of expected value produce
different choices depending on whether outcomes are framed as gains or losses.

**Operationalization:**
```
framing_effect = |P(risky_choice | gain_frame) − P(risky_choice | loss_frame)|
```

This is a **group-level** measure. A single trial cannot be labeled in isolation.
The effect is computed per participant (with experiment-level fallback if
insufficient participant-level data).

**Label rule:** `bias_framing = 1` if `framing_effect ≥ threshold` (default 0.10)

**Requirements:**
- `frame_condition` column with values matching `gain_frame_label` and `loss_frame_label`
- `risky_choice` column: binary 0/1
- Minimum 5 observations per frame condition per participant

**Scientific note:** Framing effect requires that the DECISION is equivalent
in terms of objective value. Without verifying that equivalence, a
difference in choices across conditions is not necessarily a framing effect.

### 2.3 Confirmation bias

**What it is:** Evidence is selectively sought, interpreted, or weighted in
ways that favor existing beliefs over contradicting information.

**Operationalization:**
```
asymmetry = mean(belief_update | supporting_evidence) − mean(belief_update | contradicting_evidence)
```

When evidence strengths are available, updates are normalized by strength
before averaging to control for differential evidence quality.

**Label rule:** `bias_confirmation = 1` if `asymmetry ≥ threshold` (default 0.05)

**Requirements:**
- `evidence_direction` column: `"supporting"` or `"contradicting"`
- `belief_update` column: numeric change in belief
- Optional: `evidence_strength` column for controlled normalization
- Minimum 3 trials per evidence direction per participant

**Scientific limitation:** This measure captures asymmetric *response* to
evidence. It does not directly measure selective *seeking* or selective
*recall* of evidence, which require additional experimental paradigms.

### 2.4 Overconfidence

**What it is:** Stated confidence systematically exceeds calibrated accuracy.

**Operationalization:**
```
overconfidence_gap = normalized_confidence − normalized_accuracy
```

Both confidence and accuracy are normalized to [0, 1] using their respective
instrument scales before subtraction.

**Label rule:** `bias_overconfidence = 1` if `overconfidence_gap > threshold`
(default 0.0 = any positive gap counts)

**Requirements:**
- `stated_confidence` column (numeric)
- `correct` column (numeric; 1 = correct, 0 = incorrect)
- Both must be on known, declared scales

**Scientific notes:**
- Positive gap → overconfidence; negative gap → underconfidence
- This is a per-trial measure; systematic overconfidence is inferred from
  the pattern across trials (all labeled positive when each trial shows gap > 0)
- Does not distinguish hard-easy effect from general overconfidence

---

## 3. Intensity Scale

All four biases use the same 5-level ordinal scale:

| Score | Label |
|---|---|
| 0 | No measurable bias |
| 1 | Weak |
| 2 | Moderate |
| 3 | Strong |
| 4 | Very strong |

Thresholds are **a priori** (set before seeing training data) to prevent
data leakage. Different thresholds are used per bias because the measurements
are on different scales:

| Bias | t1 | t2 | t3 | t4 | Scientific basis |
|---|---|---|---|---|---|
| Anchoring | 0.05 | 0.20 | 0.40 | 0.60 | Epley & Gilovich (2006) |
| Framing | 0.05 | 0.15 | 0.30 | 0.50 | Kühberger (1998) meta-analysis |
| Confirmation | 0.05 | 0.15 | 0.30 | 0.50 | Nickerson (1998) |
| Overconfidence | 1e-6 * | 0.10 | 0.20 | 0.35 | Lichtenstein et al. (1982) |

\* Overconfidence `t1 = 1e-6` (not 0.0) so that an exact gap of 0.0 (perfectly calibrated) maps to intensity 0. Without the epsilon, the boundary condition `value < t1` would be false at 0.0, causing a calibrated participant to be assigned intensity 1 (weak overconfidence). See `OVERCONFIDENCE_THRESHOLDS` in `biasformer/bias_intensity.py`.

Intensities are stored as float (not int) to support `NaN` for unassessable targets.

---

## 4. Output Schema

All columns added by the bias module to Person 1's trial-level DataFrame:

| Column | Type | Source |
|---|---|---|
| `bias_anchoring` | float: 0/1/NaN | operationalized |
| `bias_framing` | float: 0/1/NaN | operationalized |
| `bias_confirmation` | float: 0/1/NaN | operationalized |
| `bias_overconfidence` | float: 0/1/NaN | operationalized |
| `bias_anchoring_intensity` | float: 0–4/NaN | threshold mapping |
| `bias_framing_intensity` | float: 0–4/NaN | threshold mapping |
| `bias_confirmation_intensity` | float: 0–4/NaN | threshold mapping |
| `bias_overconfidence_intensity` | float: 0–4/NaN | threshold mapping |
| `bias_label_source` | str | provenance |
| `bias_label_valid` | bool | provenance |
| `bias_assessment_status` | str | provenance |
| `bias_label_reason` | str | provenance |
| `anchoring_effect_raw` | float/NaN | intermediate measurement |
| `framing_effect_raw` | float/NaN | intermediate measurement |
| `confirmation_asymmetry_raw` | float/NaN | intermediate measurement |
| `overconfidence_gap_raw` | float/NaN | intermediate measurement |

---

## 5. Real Data Assessment

Full evidence: `reports/person4/real_dataset_audit.md`. Labeling rules:
`reports/person4/bias_labeling_methodology.md`.

### 5.1 Summary (all 76 experiment files in Psych-101 `prompts_training.jsonl` audited)

Expanded library (2026-11-12): optimism and the conjunction fallacy now have
real labels, and recency is analysed at population level. Full evidence is in
`reports/person4/expanded_bias_methodology.md`, the candidate decisions in
`reports/person4/bias_feasibility_matrix.csv`, and the bias definitions in
`biasformer/bias_registry.py`.

| Bias | Real-data status |
|---|---|
| Overconfidence | **Supported**: `jansen2021dunningkruger/exp1.csv`, participant level, 3,192 participants. Post-test estimated score vs actual score. The actual score comes from the authors' official Qualtrics answer key (OSF er9ms), validated against their scores (3,515/3,515) and linked to every Psych-101 participant (3,192/3,192). Module: `biasformer/psych101_overconfidence.py` |
| Anchoring | Not supported: no anchor manipulation or anchor-free control in any experiment |
| Framing | Not supported: no equivalent-outcome gain/loss frames; the Ruggeri delay/speed-up-looking items are deterministic conversion artifacts |
| Confirmation | Not supported: no prior-belief + supporting/contradicting-evidence design |
| Optimism (α+ > α−) | **Supported**: `lefebvre2017behavioural` exp1+2, 65 of 77 participants, per-participant RL fit with perseveration (`psych101_asymmetric_learning.py`) |
| Conjunction/disjunction fallacy | **Supported**: `zhu2020bayesian` exp1+2, 128 participants, mean extension-rule excess (`psych101_conjunction.py`) |
| Recency | Population effect only (`wulff2018sampling`); participant reliability too low for labels (`psych101_recency.py`) |

Person 1's per-trial rows (from `run_pipeline.py`) still give
`unassessable` for every bias through the generic `label_trials` path.
That is correct, because the per-trial rows contain neither the
participant's score nor the answer key. The overconfidence labels come
from the dedicated participant-level pipeline:

```bash
python scripts/download_real_data.py        # Psych-101 + OSF files, SHA-256 verified
python scripts/build_real_bias_dataset.py   # -> output/real_bias/
python scripts/build_expanded_bias_dataset.py  # optimism, conjunction, recency, combined table
python scripts/train_real_bias.py           # -> output/real_bias/training/
```

### 5.2 Adding further real biases

Add an experiment only when its design provides the required conditions
(§1.1). Register it in `EXPERIMENT_CONDITION_METADATA`, or write a
dedicated participant-level module like `psych101_overconfidence.py`.
Document the evidence in the audit report.

---

## 6. Module Structure

```
biasformer/
  __init__.py          – package metadata
  bias_labels.py       – operationalizations → binary labels
  bias_intensity.py    – continuous measurements → ordinal intensity
  bias_heads.py        – PyTorch prediction heads (requires torch)
  bias_losses.py       – masked losses (requires torch)
  bias_metrics.py      – sklearn/scipy evaluation metrics (+ AUROC, balanced acc., QWK)
  bias_registry.py     – bias library, 0–4 semantics, forbidden inputs, feasibility matrix
  psych101_overconfidence.py – REAL-data overconfidence labels (Jansen 2021)
  psych101_asymmetric_learning.py – REAL-data optimism labels (Lefebvre 2017)
  psych101_conjunction.py – REAL-data conjunction-fallacy labels (Zhu 2020)
  psych101_recency.py  – recency, population level only (Wulff 2018)
  training.py          – seeding, masked targets, train/val loop, checkpoints (requires torch)

scripts/
  build_bias_labels.py – runnable labeling pipeline (per-trial, generic)
  run_bias_demo.py     – end-to-end demo on synthetic data
  evaluate_bias.py     – standalone evaluation and reporting
  download_real_data.py      – Psych-101 + OSF files with SHA-256 checks
  audit_psych101.py          – keyword screen of all Psych-101 experiments
  build_real_bias_dataset.py – real-data labels, provenance, splits, leakage check
  build_expanded_bias_dataset.py – expanded biases + combined label table
  train_real_bias.py         – real-data baseline training + evaluation

data/sample/
  synthetic_trials.csv – clearly labeled synthetic demonstration data

tests/
  conftest.py
  test_bias_labels.py
  test_bias_intensity.py
  test_bias_metrics.py
  test_integration.py
  test_bias_additional.py
  test_bias_heads_losses.py
  test_psych101_overconfidence.py
  test_training.py
  test_expanded_biases.py

docs/
  person4_bias_module.md  ← this file
```

---

## 7. Commands

### Run the demo pipeline (synthetic data; forward pass skipped if torch is absent)
```bash
python scripts/run_bias_demo.py
python scripts/run_bias_demo.py --output-dir output/bias_demo
```

### Label Person 1's output
```bash
python scripts/build_bias_labels.py --input output/trials_structured.parquet \
    --output output/bias_labeled.parquet --verbose
```

### Label synthetic data only
```bash
python scripts/build_bias_labels.py --synthetic --verbose
```

### Evaluate predictions
```bash
python scripts/evaluate_bias.py \
    --true output/bias_labeled_synthetic.parquet \
    --pred-cls output/predicted_cls.csv \
    --pred-int output/predicted_int.csv \
    --data-source synthetic \
    --output-dir output/evaluation
```

### Run tests
```bash
python -m pip install -r requirements.txt
python -m pytest tests/ -q        # verified 2026-11-12: 216 passed, 7 warnings
```

---

## 8. Integration with Person 2 (ModernBERT Encoder)

The `BiasHead` accepts a pooled encoder representation:

```python
from biasformer.bias_heads import BiasHead

# Instantiate with encoder hidden dimension
head = BiasHead(hidden_dim=768)  # 768 for ModernBERT-base

# During training:
# hidden: (batch, 768) pooled output from Person 2's encoder
outputs = head(hidden)

# Compute loss with Person 4's masked targets
targets = {
    'cls_targets': cls_tensor,    # (batch, 4) float 0/1 (NaN → set 0 + mask)
    'cls_mask':    cls_mask,      # (batch, 4) bool – True = valid label
    'int_targets': int_tensor,    # (batch, 4) long ordinal 0–4
    'int_mask':    int_mask,      # (batch, 4) bool
}
losses = head.compute_loss(outputs, targets)
total_loss = losses['total_loss']

# Inference:
preds = head.predict(hidden)
# preds['cls_probs']  – (batch, 4) probabilities
# preds['cls_preds']  – (batch, 4) binary 0/1
# preds['int_preds']  – (batch, 4) ordinal intensity 0–4
# preds['bias_names'] – ['anchoring', 'framing', 'confirmation', 'overconfidence']
```

The `BiasHead` is designed to plug into a multi-head architecture alongside
Person 3's feedback-learning head and next-choice prediction head. All heads
share the same encoder backbone; each head has its own linear projection.

## 9. Integration with Person 3 (RL / Feedback Head)

Person 3's feedback-learning outputs (Q-values, reward signals) can serve as
auxiliary inputs or regularizers for the bias prediction heads. Two options:

1. **Shared representation:** Person 3's head also uses the ModernBERT pooled
   representation. No code change needed; the two heads co-train with their
   respective losses.

2. **Bias-conditioned RL:** Feed bias probability estimates from `BiasHead`
   into Person 3's head as soft constraints, e.g., reduce exploration when
   high overconfidence is detected.

---

## 10. Limitations

1. **Real-data labels exist for overconfidence (3,192), optimism (65) and
   the conjunction fallacy (128)**, each from a different experiment.
   Anchoring, framing and confirmation are validated on synthetic data only;
   recency is population-level only.
2. **Framing requires equivalence verification.** The operationalization
   assumes the experimenter ensured objective equivalence between frames.
3. **Confirmation bias is limited to belief-update asymmetry.**
4. **Generic overconfidence labeler is per-trial.** The real-data
   overconfidence label is per participant (one self-assessment of a
   20-item test) and measures overestimation, not overprecision.
5. **Intensity thresholds are a priori.** This prevents leakage but may not
   be optimally calibrated.
6. **Heads have been trained on real labels only with a placeholder MLP
   encoder**, not with Person 2's ModernBERT. See
   `reports/person4/results_summary.md`.
