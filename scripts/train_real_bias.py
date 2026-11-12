"""
scripts/train_real_bias.py
==========================
Small, reproducible REAL-DATA baseline for the Person 4 bias heads.

Data   : output/real_bias/jansen_overconfidence_participants.parquet
         (built by scripts/build_real_bias_dataset.py).
Task   : predict a participant's post-test OVERCONFIDENCE label (0/1) and
         intensity (0-4) from their 20 grammar answers ONLY.  Self-reports
         (pre- and post-test estimates, difficulty ratings), the score and
         every label/measurement column are excluded from the inputs.
         Anchoring / framing / confirmation targets are all NaN (unassessable)
         and are masked out of the loss and the metrics.
Model  : FeatureEncoder (MLP over 100 one-hot answer features) → BiasHead.
         The MLP is a stand-in for Person 2's ModernBERT encoder; this is a
         baseline for the Person 4 heads, NOT the BiasFormer model.
Split  : Person 1 participant-held-out split (train/val/test), model
         selection on validation loss; the test split is evaluated once per
         seed after training.
References: majority-class / mode predictor and an L2 logistic regression
         on the same features (both fitted on train only).

Outputs (default --out-dir output/real_bias/training):
    config.json, training_history.csv (seed 42), checkpoint_seed42.pt,
    real_data_evaluation.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from biasformer.bias_labels import BIAS_INTENSITY_COLS, BIAS_LABEL_COLS, BIAS_NAMES  # noqa: E402
from biasformer.bias_metrics import (  # noqa: E402
    binary_extended_metrics,
    classification_metrics_per_bias,
    ordinal_extended_metrics,
)
from biasformer.training import (  # noqa: E402
    TrainConfig,
    fit,
    predict_arrays,
    save_checkpoint,
    save_history_csv,
    write_json,
)
from build_real_bias_dataset import FEATURE_COLS, check_no_leakage  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("train_real_bias")

N_OPTIONS = 5
OC = BIAS_NAMES.index("overconfidence")


def one_hot_answers(df: pd.DataFrame) -> np.ndarray:
    """(n, 20*5) one-hot of chosen option index; missing answer → zeros."""
    X = np.zeros((len(df), len(FEATURE_COLS) * N_OPTIONS), dtype=np.float32)
    for j, col in enumerate(FEATURE_COLS):
        v = df[col].to_numpy(dtype=float)
        ok = ~np.isnan(v)
        if ok.any() and (v[ok].max() >= N_OPTIONS or v[ok].min() < 0):
            raise ValueError(f"{col}: option index out of range")
        rows = np.nonzero(ok)[0]
        X[rows, j * N_OPTIONS + v[ok].astype(int)] = 1.0
    return X


def targets(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return df[BIAS_LABEL_COLS].to_numpy(dtype=float), df[BIAS_INTENSITY_COLS].to_numpy(dtype=float)


def evaluate_split(y_cls, y_int, prob, level) -> dict:
    yc, yi = y_cls[:, OC], y_int[:, OC]
    cls = classification_metrics_per_bias(yc, (prob >= 0.5).astype(float), "overconfidence")
    return {
        "classification": {**cls, **{k: v for k, v in binary_extended_metrics(yc, prob).items() if k != "warning"}},
        "intensity": ordinal_extended_metrics(yi, level),
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Person 4 real-data baseline")
    ap.add_argument("--data", type=Path, default=ROOT / "output/real_bias/jansen_overconfidence_participants.parquet")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/real_bias/training")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--max-epochs", type=int, default=60)
    args = ap.parse_args(argv)

    torch.set_num_threads(min(4, torch.get_num_threads()))
    df = pd.read_parquet(args.data)
    check_no_leakage(FEATURE_COLS)
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    X = {s: one_hot_answers(d) for s, d in parts.items()}
    Y = {s: targets(d) for s, d in parts.items()}
    for s in parts:
        assert np.isnan(Y[s][0][:, [i for i in range(4) if i != OC]]).all(), "non-overconfidence labels must be NaN"
    log.info("sizes: %s", {s: len(d) for s, d in parts.items()})

    # ---- reference predictors (fit on train only) ----
    from sklearn.linear_model import LogisticRegression

    tr_c, tr_i = Y["train"][0][:, OC], Y["train"][1][:, OC]
    prev = float(np.nanmean(tr_c))
    mode = float(pd.Series(tr_i[~np.isnan(tr_i)]).mode().iloc[0])
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(X["train"], tr_c.astype(int))
    lr_int = LogisticRegression(C=1.0, max_iter=4000).fit(X["train"], tr_i.astype(int))
    references = {}
    for s in ("val", "test"):
        yc, yi = Y[s]
        n = len(yc)
        references[s] = {
            "majority_class_and_mode": evaluate_split(yc, yi, np.full(n, prev), np.full(n, mode)),
            "logistic_regression_same_features": evaluate_split(
                yc, yi, lr.predict_proba(X[s])[:, 1], lr_int.predict(X[s]).astype(float)),
        }

    # ---- neural baseline, several seeds ----
    runs, main_history, main_model, main_cfg = [], None, None, None
    for seed in args.seeds:
        cfg = TrainConfig(seed=seed, max_epochs=args.max_epochs,
                          extra={"features": "one-hot of 20 grammar answers (100 dims)",
                                 "excluded_inputs": "all self-reports, score, labels"})
        t0 = time.time()
        model, history = fit(X["train"], *Y["train"], X["val"], *Y["val"], cfg)
        best = min(history, key=lambda h: h["val_total_loss"])
        res = {"seed": seed, "epochs_run": len(history), "best_epoch": int(best["epoch"]),
               "best_val_total_loss": best["val_total_loss"], "train_seconds": round(time.time() - t0, 2)}
        for s in ("val", "test"):
            pr = predict_arrays(model, torch.as_tensor(X[s]))
            res[s] = evaluate_split(*Y[s], pr["cls_probs"][:, OC], pr["int_preds"][:, OC])
            # Masked biases must produce no metric (no labels)
            for b in ("anchoring", "framing", "confirmation"):
                j = BIAS_NAMES.index(b)
                assert np.isnan(Y[s][0][:, j]).all()
        runs.append(res)
        log.info("seed %d: best epoch %d  test AUROC=%.3f  test QWK=%s", seed, res["best_epoch"],
                 res["test"]["classification"]["auroc"], res["test"]["intensity"]["quadratic_weighted_kappa"])
        if seed == args.seeds[0]:
            main_history, main_model, main_cfg = history, model, cfg

    def agg(path):
        vals = []
        for r in runs:
            v = r
            for k in path:
                v = v[k]
            vals.append(v)
        vals = [v for v in vals if v is not None]
        return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "n": len(vals)}

    summary = {name: agg(path) for name, path in {
        "test_auroc": ("test", "classification", "auroc"),
        "test_balanced_accuracy": ("test", "classification", "balanced_accuracy"),
        "test_f1": ("test", "classification", "f1"),
        "test_intensity_qwk": ("test", "intensity", "quadratic_weighted_kappa"),
        "test_intensity_mae": ("test", "intensity", "mae"),
        "test_intensity_exact_accuracy": ("test", "intensity", "exact_accuracy"),
    }.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_history_csv(main_history, args.out_dir / "training_history.csv")
    save_checkpoint(main_model, main_cfg, args.out_dir / f"checkpoint_seed{args.seeds[0]}.pt",
                    extra={"feature_cols": FEATURE_COLS, "n_options": N_OPTIONS, "data": str(args.data.name)})
    config = {"train_config": asdict(main_cfg), "seeds": args.seeds, "torch": torch.__version__,
              "device": "cpu", "features": FEATURE_COLS, "n_features": int(X["train"].shape[1])}
    write_json(config, args.out_dir / "config.json")

    report = {
        "data_source": "real",
        "data_source_note": (
            "REAL Psych-101 data (jansen2021dunningkruger/exp1.csv, 3,192 participants). Only overconfidence "
            "is assessable; anchoring/framing/confirmation have no valid labels and no metrics. Inputs are the "
            "20 grammar answers only. Encoder is a small MLP placeholder, not ModernBERT."
        ),
        "task": "participant-level overconfidence (overestimation) label 0/1 and intensity 0-4",
        "split_sizes": {s: int(len(d)) for s, d in parts.items()},
        "label_distribution": {s: {"positive_rate": float(np.nanmean(Y[s][0][:, OC])),
                                   "intensity_counts": {str(int(k)): int(v) for k, v in
                                                        pd.Series(Y[s][1][:, OC]).value_counts().sort_index().items()}}
                               for s in parts},
        "unassessable_biases": ["anchoring", "framing", "confirmation"],
        "main_run_seed": args.seeds[0],
        "runs": runs,
        "seed_summary_test": summary,
        "reference_predictors": references,
        "reference_fit_note": "Reference predictors fitted on train only; train prevalence=%.4f, train intensity mode=%d" % (prev, mode),
    }
    write_json(report, args.out_dir / "real_data_evaluation.json")
    log.info("summary: %s", json.dumps(summary))
    return report


if __name__ == "__main__":
    main()
