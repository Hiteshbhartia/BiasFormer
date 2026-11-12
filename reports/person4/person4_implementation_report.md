# Person 4 implementation report: cognitive-bias identification and intensity

> Historical document: its anchoring/confirmation coverage predates `three_bias_analysis.json`. Current evidence is an exploratory population-level anchoring association with an inconclusive placebo comparison (difference 0.0145, 95% CI [-0.0127, 0.0426], p=0.156; no individual labels), unsupported real-data framing with a separate synthetic demo, and 462 assessable confirmation labels with separate kappa perseveration and no predictive training. See `person4_final_implementation_report.md` and `test_run_history.md` for current evidence and test provenance.

> **Superseded.** This report describes commit `e3dcc27` (overconfidence only).
> The current state is in `person4_final_implementation_report.md` and
> `expanded_bias_methodology.md`. Numbers below are kept for history.

**Role:** Person 4, bias classification (4 biases) and bias intensity
(ordinal 0–4). Integration, ablations and statistical analysis belong to
Person 5 and are not done here. Person 2's ModernBERT encoder and Person 3's
feedback/RL module were not modified. Person 3's code lives on branch
`person-3-reward-feedback` under `person3/` and does not overlap with any
file changed here.

## 1. Starting point (audit)

Already in the repository from earlier Person 4 commits:
- `bias_labels.py`: four operationalizations with NaN = unassessable;
- `bias_intensity.py`: a-priori 0–4 thresholds;
- `bias_heads.py` / `bias_losses.py`: PyTorch heads and masked losses;
- `bias_metrics.py`;
- the labeling, demo and evaluation scripts;
- a synthetic sample.

Uncommitted working-tree changes present at the start were reviewed, kept
and are covered by `tests/test_bias_heads_losses.py`:
- rank-consistent (CORAL-style) ordinal head with strictly ordered
  thresholds;
- `MaskedOrdinalLoss` computed from logits, which avoids zero gradients
  when the sigmoid saturates;
- `pos_weight` registered as a buffer, so it moves with `.to(device)`;
- `BiasHead.predict()` restores the caller's train/eval mode;
- empty-mask losses stay attached to the graph.

Problems found:

| # | Finding | Action |
|---|---|---|
| 1 | Local `data/psych101/prompts_training.jsonl` was a **truncated download** (329/859 MB); the audit script crashed | Resumed, SHA-256-verified; added `scripts/download_real_data.py` (resume + hash check); pipeline rejects malformed files |
| 2 | Bias module had **never touched real labels**: all 7 selected experiments are unassessable under Person 1's per-trial schema | Audited all 76 experiment files; built a participant-level real-data pipeline for the one defensible case |
| 3 | Wrong experiment descriptions (peterson = "Bayesian updating", frey2017risk = "risk aversion across domains", ruggeri = "globalizability of findings") | Corrected from Centaur `experiments.csv` + transcripts |
| 4 | No training loop, seeding, checkpointing or real evaluation | Added `biasformer/training.py`, `scripts/train_real_bias.py` |
| 5 | Metrics lacked imbalance- and ordinal-aware scores (positives are 67 % in real data, so F1 alone misleads) | Added AUROC, balanced accuracy, Brier, quadratic-weighted kappa, within-±1 accuracy |
| 6 | Synthetic demo: head initialisation unseeded (losses changed every run); "predictions" were a simulated noisy predictor but README called them "perfect self-predictions" | Seeded; report now labels predictions as simulated; README corrected |
| 7 | README test count (121) stale; `torch` listed as optional even though heads/training need it | README updated to the verified 190; `torch>=2.0` in `requirements.txt` |
| 8 | README split text said 70/15/15; Person 1's code uses 80/10/10 (seed 42) | Person 4 reuses Person 1's **function** so splits match the code; README text corrected; Person 1's code untouched |

## 2. What was added or changed

| File | Change |
|---|---|
| `biasformer/psych101_overconfidence.py` (new) | Jansen transcript parser (self-assessments by question wording, answers resolved by option text), Qualtrics answer-key loader, key validation against OSF `SC0`, OSF fingerprint cross-check, participant-level overconfidence labels/intensity/provenance |
| `biasformer/training.py` (new) | `set_seed`, NaN→mask target tensors with value validation, train-only `pos_weight`, `FeatureEncoder` placeholder, `EncoderWithBiasHead`, `run_epoch`/`fit` (early stopping, grad clipping), `predict_arrays`, checkpoint save/load, strict-JSON writer |
| `biasformer/bias_metrics.py` | + `binary_extended_metrics`, `ordinal_extended_metrics` (existing outputs unchanged) |
| `biasformer/bias_labels.py` | Metadata descriptions corrected; Jansen entry points to the real-data module |
| `biasformer/bias_heads.py`, `bias_losses.py` | Pre-existing uncommitted fixes listed in §1, now committed |
| `scripts/download_real_data.py` (new) | Downloads Psych-101 + OSF files, resumable, SHA-256 verified |
| `scripts/audit_psych101.py` (new) | Keyword screen over all experiments → `reports/person4/psych101_experiment_audit.csv` |
| `scripts/build_real_bias_dataset.py` (new) | Real-data pipeline (7 steps, hard-fails on any validation mismatch), saves parquet/CSV + manifest |
| `scripts/train_real_bias.py` (new) | Real-data baseline, 5 seeds, reference predictors, evaluation JSON, history, checkpoint |
| `scripts/run_bias_demo.py` | Seeded head init; writes `demo_summary.json`; simulated predictions labelled |
| `tests/test_psych101_overconfidence.py`, `tests/test_training.py` (new) | 29 tests (parser, key, labels, unassessable cases, OSF linkage, training determinism, masking gradients, checkpoint round-trip, metrics) |
| `requirements.txt`, `.gitignore`, `README.md`, `docs/person4_bias_module.md` | Updated |

One genuine bug was found by the new tests and fixed. An answer whose text
does not match any official option was being scored as *wrong*. That
silently lowers the score and inflates overconfidence. It now makes the
score unassessable.

## 3. Biases: supported vs not

* **Overconfidence:** supported. Jansen et al. (2021) grammar test:
  post-test estimated score vs actual score from the official key. Intensity
  0–4 is genuine (continuous gap, a-priori thresholds). See
  `bias_labeling_methodology.md`.
* **Anchoring, framing, confirmation:** not supported by any Psych-101
  experiment. All values are NaN with reasons. See `real_dataset_audit.md`
  §4 for the evidence; the framing case includes the Ruggeri
  artifact analysis. Their code paths are validated only on synthetic data
  and must not be described as validated on real data.

## 4. 0–4 intensity scale

0 none · 1 weak · 2 moderate · 3 strong · 4 very strong. Per-bias
thresholds are fixed a priori in `biasformer/bias_intensity.py`. For
overconfidence the gap cut-offs are 0 / 0.10 / 0.20 / 0.35, which equals
1, 2–3, 4–6 and ≥7 over-estimated items out of 20. Binary label = 1 ⇔
intensity ≥ 1. Missing means NaN, never 0.

## 5. Results

See `results_summary.md` (tests 190/190; real-data test AUROC 0.72,
QWK 0.44 vs majority 0.50 / 0.00; synthetic numbers are software checks
only).

## 6. Integration instructions for Person 5

**Contract.** Any encoder that returns a pooled `(batch, hidden_dim)`
tensor can drive the heads:

```python
from biasformer.bias_heads import BiasHead
from biasformer.training import make_target_tensors, positive_class_weights

head = BiasHead(hidden_dim=encoder_hidden_size,          # e.g. 768 for ModernBERT-base
                pos_weight=positive_class_weights(y_train_cls))  # train labels only
pooled = encoder(input_ids, attention_mask)               # (B, H) — Person 2's pooling
out = head(pooled)                                        # BiasHeadOutput
targets = make_target_tensors(y_cls_batch, y_int_batch, device=pooled.device)
losses = head.compute_loss(out, targets)                  # {'cls_loss','int_loss','total_loss'}
total = feedback_loss + lambda_bias * losses["total_loss"]  # Person 3 term: weighting is Person 5's call
preds = head.predict(pooled)   # cls_probs (B,4), cls_preds (B,4), int_preds (B,4) in 0..4
```

* **Bias order:** `["anchoring", "framing", "confirmation", "overconfidence"]`.
* **Targets:** float arrays `(n, 4)`, NaN = unassessable.
  `make_target_tensors` builds the masks, and masked entries give exactly
  zero gradient (tested).
* **Real labels:** `output/real_bias/jansen_overconfidence_participants.parquet`,
  one row per participant, with `split` already assigned by Person 1's
  function. Columns: `bias_*` and `bias_*_intensity`.
* **Text input for ModernBERT.** Build it from the Psych-101 transcript
  **with every `You say <<…>>` self-assessment response and its question
  removed**. Those are the label inputs. Allowed inputs: instructions plus
  `Q1..Q20` and the chosen keys. `SELF_REPORT_FIELDS` and
  `build_real_bias_dataset.FORBIDDEN_FEATURE_COLS` list what must not reach
  the encoder; call `check_no_leakage` on any tabular feature list.
* **Label granularity:** labels are per participant, not per trial. Pool
  over the whole session, or attach the participant label to the
  final-step representation. Do not copy it onto each trial as if it were
  trial-level evidence.
* **Metrics:** use `binary_extended_metrics` (AUROC, balanced accuracy)
  and `ordinal_extended_metrics` (QWK, MAE). Compare against the reference
  predictors in `real_data_evaluation.json`. Do not report F1 alone.
* **Not provided (Person 5 scope):** joint training with the
  ModernBERT/feedback model, ablations, significance tests,
  cross-experiment evaluation.

## 7. Limitations

1. Real-data labels exist for **one bias in one experiment** (3,192
   participants). Three of the four outputs are never supervised on real
   data. A model trained on this data says nothing about them.
2. Overconfidence here is overestimation on a single 20-item test. It
   includes regression-to-the-mean and noise, and it is not item-level
   calibration or overprecision.
3. Ground-truth correctness depends on an external file (OSF). The key is
   validated against the authors' scores, but the label is not computable
   from Psych-101 alone.
4. The baseline encoder is a small MLP on answer one-hots, not ModernBERT.
   Its AUROC (0.72) is only slightly above logistic regression (0.71).
5. Each evaluation split has only ~320 participants, and the
   validation/test gap (AUROC 0.66 vs 0.72) shows that sampling
   variability is substantial. No confidence intervals or significance
   tests were computed; that is Person 5's statistical analysis.
6. 323 of the 3,515 OSF participants are not in the public Psych-101
   training file; results cover the 3,192 that are.
