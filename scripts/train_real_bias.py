"""
scripts/train_real_bias.py
==========================
Reproducible, bias-specific REAL-DATA baselines for the Person 4 heads.

For every bias with real labels (``bias_registry.REAL_DATA_BIASES``) the
script either trains a baseline or records WHY it did not:

* a baseline is trained only when (a) a non-leaky input representation
  exists for that bias and (b) both the validation and the test split
  contain at least ``MIN_EVAL_PARTICIPANTS`` labeled participants;
* otherwise the bias is reported with its sample counts and the reason.

overconfidence (jansen2021dunningkruger, 3,192 participants)
    Input : one-hot of the 20 chosen grammar answers (100 dims).  All
            self-reports, the score and every label/measurement column are
            excluded (checked by ``check_no_leakage``).
    Model : FeatureEncoder (MLP, placeholder for Person 2's ModernBERT)
            → BiasHead(bias_names=["overconfidence"]).
optimism, conjunction_fallacy
    Too few participants for held-out evaluation (77 and 128 in total), and
    their labels are deterministic functions of the whole transcript, so a
    transcript-reading model would recompute rather than predict them.

Split : Person 1 participant-held-out split; model selection on validation
        loss; test evaluated once per seed.
References: majority-class / mode and L2 logistic regression on the same
        features, fitted on train only.

Outputs (default --out-dir output/real_bias/training):
    config.json, training_history.csv (first seed), checkpoint_<bias>_seed<s>.pt,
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

from biasformer.bias_metrics import (  # noqa: E402
    binary_extended_metrics,
    classification_metrics_per_bias,
    ordinal_extended_metrics,
)
from biasformer.bias_registry import REAL_DATA_BIASES, REGISTRY  # noqa: E402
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
MIN_EVAL_PARTICIPANTS = 100  # per evaluation split; below this AUROC/QWK are too unstable to report

#: bias → (label table, feature builder name or None, reason when no non-leaky input exists)
TRAINABLE_INPUTS = {
    "overconfidence": ("jansen_overconfidence_participants.parquet", "grammar_answers_one_hot", None),
    "optimism": ("bias_labels_all.parquet", None,
                 "label is a model fit of the participant's full choice/outcome sequence; no separate behaviour "
                 "is available as non-leaky input"),
    "conjunction_fallacy": ("bias_labels_all.parquet", None,
                            "label is a deterministic function of all of the participant's probability estimates; "
                            "no separate behaviour is available as non-leaky input"),
}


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


def targets(df: pd.DataFrame, bias: str) -> tuple[np.ndarray, np.ndarray]:
    """(n, 1) label and intensity arrays for a single-bias head."""
    return df[[f"bias_{bias}"]].to_numpy(dtype=float), df[[f"bias_{bias}_intensity"]].to_numpy(dtype=float)


def evaluate_split(y_cls, y_int, prob, level, bias: str) -> dict:
    yc, yi = y_cls[:, 0], y_int[:, 0]
    cls = classification_metrics_per_bias(yc, (prob >= 0.5).astype(float), bias)
    return {
        "classification": {**cls, **{k: v for k, v in binary_extended_metrics(yc, prob).items() if k != "warning"}},
        "intensity": ordinal_extended_metrics(yi, level),
    }


def label_counts(df: pd.DataFrame, bias: str) -> dict:
    out = {}
    for s in ("train", "val", "test"):
        d = df[df["split"] == s]
        lab = d[f"bias_{bias}"]
        out[s] = {"n_labeled": int(lab.notna().sum()), "n_positive": int((lab == 1).sum()),
                  "n_negative": int((lab == 0).sum()),
                  "intensity_counts": {str(int(k)): int(v) for k, v in
                                       d[f"bias_{bias}_intensity"].value_counts().sort_index().items()}}
    return out


def train_overconfidence(df: pd.DataFrame, seeds: list[int], max_epochs: int, out_dir: Path) -> dict:
    bias = "overconfidence"
    check_no_leakage(FEATURE_COLS)
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    X = {s: one_hot_answers(d) for s, d in parts.items()}
    Y = {s: targets(d, bias) for s, d in parts.items()}

    from sklearn.linear_model import LogisticRegression

    tr_c, tr_i = Y["train"][0][:, 0], Y["train"][1][:, 0]
    prev = float(np.nanmean(tr_c))
    mode = float(pd.Series(tr_i[~np.isnan(tr_i)]).mode().iloc[0])
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(X["train"], tr_c.astype(int))
    lr_int = LogisticRegression(C=1.0, max_iter=4000).fit(X["train"], tr_i.astype(int))
    references = {}
    for s in ("val", "test"):
        yc, yi = Y[s]
        n = len(yc)
        references[s] = {
            "majority_class_and_mode": evaluate_split(yc, yi, np.full(n, prev), np.full(n, mode), bias),
            "logistic_regression_same_features": evaluate_split(
                yc, yi, lr.predict_proba(X[s])[:, 1], lr_int.predict(X[s]).astype(float), bias),
        }

    runs, first = [], None
    for seed in seeds:
        cfg = TrainConfig(seed=seed, max_epochs=max_epochs, bias_names=[bias],
                          extra={"features": "one-hot of 20 grammar answers (100 dims)",
                                 "excluded_inputs": "all self-reports, score, labels"})
        t0 = time.time()
        model, history = fit(X["train"], *Y["train"], X["val"], *Y["val"], cfg)
        best = min(history, key=lambda h: h["val_total_loss"])
        res = {"seed": seed, "epochs_run": len(history), "best_epoch": int(best["epoch"]),
               "best_val_total_loss": best["val_total_loss"], "train_seconds": round(time.time() - t0, 2)}
        for s in ("val", "test"):
            pr = predict_arrays(model, torch.as_tensor(X[s]))
            res[s] = evaluate_split(*Y[s], pr["cls_probs"][:, 0], pr["int_preds"][:, 0], bias)
        runs.append(res)
        log.info("%s seed %d: best epoch %d  test AUROC=%.3f  QWK=%s", bias, seed, res["best_epoch"],
                 res["test"]["classification"]["auroc"], res["test"]["intensity"]["quadratic_weighted_kappa"])
        if first is None:
            first = (seed, model, history, cfg)

    def agg(*path):
        vals = []
        for r in runs:
            v = r
            for k in path:
                v = v[k]
            if v is not None:
                vals.append(v)
        return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n": len(vals)}

    summary = {
        "test_auroc": agg("test", "classification", "auroc"),
        "test_balanced_accuracy": agg("test", "classification", "balanced_accuracy"),
        "test_f1": agg("test", "classification", "f1"),
        "test_intensity_qwk": agg("test", "intensity", "quadratic_weighted_kappa"),
        "test_intensity_mae": agg("test", "intensity", "mae"),
        "test_intensity_exact_accuracy": agg("test", "intensity", "exact_accuracy"),
        "test_intensity_within_one_accuracy": agg("test", "intensity", "within_one_accuracy"),
    }
    seed0, model0, hist0, cfg0 = first
    save_history_csv(hist0, out_dir / "training_history.csv")
    ckpt = out_dir / f"checkpoint_{bias}_seed{seed0}.pt"
    save_checkpoint(model0, cfg0, ckpt, extra={"feature_cols": FEATURE_COLS, "n_options": N_OPTIONS,
                                               "bias": bias, "label_table": "jansen_overconfidence_participants.parquet"})
    write_json({"train_config": asdict(cfg0), "seeds": seeds, "torch": torch.__version__, "device": "cpu",
                "features": FEATURE_COLS, "n_features": int(X["train"].shape[1])}, out_dir / "config.json")
    return {
        "status": "trained",
        "task": "participant-level overconfidence (overestimation) label 0/1 and intensity 0-4 from the 20 grammar answers",
        "split_sizes": {s: int(len(d)) for s, d in parts.items()},
        "main_run_seed": seed0,
        "checkpoint": ckpt.name,
        "runs": runs,
        "seed_summary_test": summary,
        "reference_predictors": references,
        "reference_fit_note": f"fitted on train only; train prevalence={prev:.4f}, train intensity mode={int(mode)}",
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Person 4 bias-specific real-data baselines")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "output/real_bias")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/real_bias/training")
    ap.add_argument("--biases", nargs="+", default=REAL_DATA_BIASES, choices=REAL_DATA_BIASES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--max-epochs", type=int, default=60)
    args = ap.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "data_source": "real",
        "data_source_note": (
            "REAL Psych-101 data. Each bias is evaluated separately on its own experiment(s); metrics are never "
            "pooled across biases. Encoder is a small MLP placeholder, not ModernBERT. Synthetic data are not used."
        ),
        "min_eval_participants_per_split": MIN_EVAL_PARTICIPANTS,
        "biases": {},
    }
    for bias in args.biases:
        table, feats, no_input_reason = TRAINABLE_INPUTS[bias]
        path = args.data_dir / table
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run build_real_bias_dataset.py and build_expanded_bias_dataset.py")
        df = pd.read_parquet(path)
        df = df[df[f"bias_{bias}"].notna()] if bias != "overconfidence" else df
        counts = label_counts(df, bias)
        entry = {"experiments": list(REGISTRY[bias].experiments), "label_counts": counts}
        small = [s for s in ("val", "test") if counts[s]["n_labeled"] < MIN_EVAL_PARTICIPANTS]
        if feats is None or small:
            reasons = []
            if small:
                reasons.append("too few labeled participants for held-out evaluation: "
                               + ", ".join(f"{s}={counts[s]['n_labeled']}" for s in small)
                               + f" (< {MIN_EVAL_PARTICIPANTS})")
            if feats is None:
                reasons.append(no_input_reason)
            entry.update({"status": "not_trained", "reason": "; ".join(reasons)})
            log.info("%s: NOT trained - %s", bias, entry["reason"])
        else:
            entry.update(train_overconfidence(df, args.seeds, args.max_epochs, args.out_dir))
        report["biases"][bias] = entry
    write_json(report, args.out_dir / "real_data_evaluation.json")
    log.info("wrote %s", args.out_dir / "real_data_evaluation.json")
    return report


if __name__ == "__main__":
    main()
