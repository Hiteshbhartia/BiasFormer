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

### 5.1 Psych-101 experiments (7 selected)

None of the 7 currently selected experiments can be assessed for any of the
four biases using Person 1's output schema. The reasons:

| Experiment | Why unassessable |
|---|---|
| `jansen2021dunningkruger` | No anchor/frame/evidence columns; confidence possibly extractable from text but not yet implemented |
| `peterson2021using` | No relevant condition columns |
| `wulff2018description` | No anchor/frame columns |
| `wulff2018sampling` | No anchor/frame columns |
| `frey2017risk` | No anchor/frame columns |
| `frey2017cct` | No anchor/frame columns |
| `ruggeri2022globalizability` | No relevant condition columns |

This is the **scientifically correct outcome** for this dataset, not a failure.
The pipeline reports `unassessable` rather than inventing labels.

### 5.2 Expanding to real bias measurement

To assess biases on real data, one of the following is needed:
1. **Find experiments in Psych-101** that include the required condition columns
   (anchor vs. neutral, gain vs. loss frame, etc.) and add them to
   `EXPERIMENT_CONDITION_METADATA` in `biasformer/bias_labels.py`
2. **Add expert annotations** by loading a separate annotation file and
   joining on participant/trial identifiers
3. **Extract from transcript text** — for example, `jansen2021dunningkruger`
   may contain confidence ratings in the `state` text field that could be
   parsed and added as structured columns

---

## 6. Module Structure

```
biasformer/
  __init__.py          – package metadata
  bias_labels.py       – operationalizations → binary labels
  bias_intensity.py    – continuous measurements → ordinal intensity
  bias_heads.py        – PyTorch prediction heads (requires torch)
  bias_losses.py       – masked losses (requires torch)
  bias_metrics.py      – sklearn/scipy evaluation metrics

scripts/
  build_bias_labels.py – runnable labeling pipeline
  run_bias_demo.py     – end-to-end demo on synthetic data
  evaluate_bias.py     – standalone evaluation and reporting

data/sample/
  synthetic_trials.csv – clearly labeled synthetic demonstration data

tests/
  conftest.py
  test_bias_labels.py
  test_bias_intensity.py
  test_bias_metrics.py
  test_integration.py

docs/
  person4_bias_module.md  ← this file
```

---

## 7. Commands

### Run the demo pipeline (no real data or PyTorch needed)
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
# All tests (no torch required)
python -m pytest tests/test_bias_labels.py tests/test_bias_intensity.py tests/test_bias_metrics.py tests/test_integration.py -v

# With coverage
python -m pytest tests/ -v --tb=short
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

1. **No real-data bias labels yet.** All four biases are unassessable on the
   current 7-experiment Psych-101 subset because the required condition
   columns are absent.

2. **Framing requires equivalence verification.** The framing operationalization
   assumes the experimenter ensured objective equivalence between frames. This
   cannot be verified computationally from trial text alone.

3. **Confirmation bias is limited to belief-update asymmetry.** Selective
   information seeking and selective recall require additional experimental
   paradigms not present in Psych-101.

4. **Overconfidence threshold is per-trial.** This flags any trial where
   confidence > accuracy. Systematic overconfidence should be evaluated at
   the participant level across multiple trials.

5. **Intensity thresholds are a priori.** This prevents data leakage but also
   means thresholds may not be optimally calibrated for all experiments.

6. **PyTorch heads not tested on real gradients** (torch not installed in
   current environment). The forward pass and loss computation are implemented
   per specification and tested with mock data in the demo script when torch
   is available.
