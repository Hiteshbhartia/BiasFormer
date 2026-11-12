"""
scripts/train_three_bias.py
===========================
Bias-specific REAL-DATA training/evaluation for anchoring, framing and
confirmation bias - only where it is scientifically defensible.

confirmation  TRAINED if ≥ 200 assessable participants and ≥ 30 per class.
    Labels : output/real_bias/confirmation_fits.csv (garcia2023 part 1,
             CPC18 feedback trials).
    Inputs : biasformer.confirmation_features - garcia parts 2+3 and CPC18
             no-feedback choices only (label-defining trials are excluded and
             checked).  Missing-block values imputed with fold-train means,
             standardised on fold-train only.
    Model  : FeatureEncoder (MLP placeholder for Person 2's encoder) →
             BiasHead with four ordered outputs (only confirmation unmasked) with masked BCE + ordinal loss.
    Eval   : participant-level stratified 5-fold CV (strata = experiment
             family × label), repeated for 5 seeds; inner 15 % validation
             split for early stopping; pooled out-of-fold metrics.
             References on the same folds: majority/mode, logistic regression.
    Final  : one model trained on Person 1's train split (early stopping on
             its val split) is checkpointed for integration.
anchoring, framing  NOT trained (no individual labels) - recorded with reasons.

Outputs: output/real_bias/four_bias_confirmation_training/
    three_bias_real_data_metrics.json, four_bias_confirmation_training_history.csv,
    checkpoint_confirmation_seed42.pt, config.json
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from biasformer.bias_metrics import binary_extended_metrics, ordinal_extended_metrics  # noqa: E402
from biasformer.confirmation_features import FEATURE_NAMES, features_for, to_matrix  # noqa: E402
from biasformer.psych101_confirmation import EXPERIMENTS as CONF_EXPERIMENTS  # noqa: E402
from biasformer.training import TrainConfig, fit, predict_arrays, save_checkpoint, write_json, bias_specific_targets
from biasformer.bias_schema import BIAS_NAMES  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("train_three_bias")

MIN_ASSESSABLE = 200
MIN_PER_CLASS = 30
BIAS = "confirmation"


def load_texts(path: Path, experiments: set) -> dict:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["experiment"] in experiments:
                out[(r["experiment"], str(r["participant"]))] = r["text"]
    return out


def standardise(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    return [(Xtr - mu) / sd] + [(X - mu) / sd for X in others], (mu, sd)


def metrics(yc, yi, prob, level) -> dict:
    return {"classification": binary_extended_metrics(yc, prob), "intensity": ordinal_extended_metrics(yi, level)}


def bootstrap_ci(yc, yi, prob, level, n=1000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    au, qw = [], []
    for _ in range(n):
        i = rng.integers(0, len(yc), len(yc))
        m = metrics(yc[i], yi[i], prob[i], level[i])
        if m["classification"].get("auroc") is not None:
            au.append(m["classification"]["auroc"])
        if m["intensity"].get("quadratic_weighted_kappa") is not None:
            qw.append(m["intensity"]["quadratic_weighted_kappa"])
    pct = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if x else None  # noqa: E731
    return {"auroc_ci95": pct(au), "qwk_ci95": pct(qw), "n_boot": n}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Person 4 three-bias real-data training")
    ap.add_argument("--psych101", type=Path, default=ROOT / "data/psych101/prompts_training.jsonl")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "output/real_bias")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/real_bias/four_bias_confirmation_training")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-epochs", type=int, default=80)
    args = ap.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    analysis = json.loads((ROOT / "reports/person4/three_bias_analysis.json").read_text(encoding="utf-8"))

    report: dict = {
        "data_source": "real",
        "note": ("REAL Psych-101 data only. Each bias evaluated separately. Encoder is an MLP placeholder for "
                 "Person 2's ModernBERT; metrics are not BiasFormer results."),
        "biases": {},
    }
    report["biases"]["anchoring"] = {
        "status": "not_trained",
        "reason": ("no individual labels: participant-level assimilation slope has split-half reliability "
                   f"{analysis['anchoring']['participant_reliability']['split_half_r']:.3f}; anchoring is reported as a "
                   "exploratory association; placebo comparison inconclusive (three_bias_analysis.json['anchoring']['population_effect'])"),
        "population_effect": analysis["anchoring"]["population_effect"],
    }
    report["biases"]["framing"] = {"status": "not_trained",
                                   "reason": "no equivalent-outcome frame manipulation in Psych-101 - no labels exist"}

    fits = pd.read_csv(args.data_dir / "confirmation_fits.csv", dtype={"participant": str})
    lab = fits[fits["bias_confirmation"].notna()].reset_index(drop=True)
    n_pos, n_neg = int((lab.bias_confirmation == 1).sum()), int((lab.bias_confirmation == 0).sum())
    counts = {"n_participants": int(len(fits)), "n_assessable": int(len(lab)), "n_unassessable": int(len(fits) - len(lab)),
              "n_positive": n_pos, "n_negative": n_neg,
              "positive_rate": n_pos / max(len(lab), 1),
              "intensity_counts": {str(int(k)): int(v) for k, v in lab["bias_confirmation_intensity"].value_counts().sort_index().items()},
              "person1_split_assessable": {s: int((lab.split == s).sum()) for s in ("train", "val", "test")}}
    if len(lab) < MIN_ASSESSABLE or min(n_pos, n_neg) < MIN_PER_CLASS:
        report["biases"][BIAS] = {"status": "not_trained", "label_counts": counts,
                                  "reason": f"needs ≥{MIN_ASSESSABLE} assessable and ≥{MIN_PER_CLASS} per class"}
        write_json(report, args.out_dir / "three_bias_real_data_metrics.json")
        return report

    log.info("extracting non-leaky features for %d participants", len(lab))
    texts = load_texts(args.psych101, set(CONF_EXPERIMENTS))
    rows = [features_for(e, texts[(e, p)]) for e, p in zip(lab.experiment, lab.participant)]
    yc = lab["bias_confirmation"].to_numpy(float)
    yi = lab["bias_confirmation_intensity"].to_numpy(float)
    fam = np.where(lab.experiment.str.startswith("garcia"), "garcia2023", "cpc18")
    strata = np.asarray([f"{f}_{int(c)}" for f, c in zip(fam, yc)])

    oof = {s: {"prob": np.full(len(lab), np.nan), "level": np.full(len(lab), np.nan),
               "lr_prob": np.full(len(lab), np.nan), "lr_level": np.full(len(lab), np.nan),
               "maj_prob": np.full(len(lab), np.nan), "maj_level": np.full(len(lab), np.nan)} for s in args.seeds}
    history = []
    t0 = time.time()
    for seed in args.seeds:
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=seed)
        for k, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(lab)), strata)):
            fit_idx, val_idx = train_test_split(tr_idx, test_size=0.15, random_state=seed, stratify=strata[tr_idx])
            Xfit, means = to_matrix([rows[i] for i in fit_idx])
            Xval, _ = to_matrix([rows[i] for i in val_idx], means)
            Xte, _ = to_matrix([rows[i] for i in te_idx], means)
            (Xfit, Xval, Xte), _ = standardise(Xfit, Xval, Xte)
            cfg = TrainConfig(seed=seed * 100 + k, hidden_dim=32, dropout=0.2, lr=1e-3, weight_decay=1e-3,
                              batch_size=32, max_epochs=args.max_epochs, patience=10, bias_names=list(BIAS_NAMES))
            model, hist = fit(Xfit, *bias_specific_targets(yc[fit_idx], yi[fit_idx], BIAS), Xval, *bias_specific_targets(yc[val_idx], yi[val_idx], BIAS), cfg)
            for h in hist:
                history.append({"bias": BIAS, "seed": seed, "fold": k, **h})
            pr = predict_arrays(model, torch.as_tensor(Xte, dtype=torch.float32))
            oof[seed]["prob"][te_idx] = pr["cls_probs"][:, 2]
            oof[seed]["level"][te_idx] = pr["int_preds"][:, 2]
            # references on the same fold (train = fit + val, as the reference has no early stopping)
            Xtr_all, m2 = to_matrix([rows[i] for i in tr_idx])
            Xte2, _ = to_matrix([rows[i] for i in te_idx], m2)
            (Xtr_all, Xte2), _ = standardise(Xtr_all, Xte2)
            lr = LogisticRegression(C=1.0, max_iter=4000).fit(Xtr_all, yc[tr_idx].astype(int))
            lri = LogisticRegression(C=1.0, max_iter=4000).fit(Xtr_all, yi[tr_idx].astype(int))
            oof[seed]["lr_prob"][te_idx] = lr.predict_proba(Xte2)[:, 1]
            oof[seed]["lr_level"][te_idx] = lri.predict(Xte2)
            oof[seed]["maj_prob"][te_idx] = yc[tr_idx].mean()
            oof[seed]["maj_level"][te_idx] = pd.Series(yi[tr_idx]).mode().iloc[0]
        log.info("seed %d done (%.0fs)", seed, time.time() - t0)

    per_seed = {}
    for seed in args.seeds:
        o = oof[seed]
        per_seed[seed] = {
            "mlp_biashead": metrics(yc, yi, o["prob"], o["level"]),
            "logistic_regression": metrics(yc, yi, o["lr_prob"], o["lr_level"]),
            "majority_mode": metrics(yc, yi, o["maj_prob"], o["maj_level"]),
            "by_family_mlp": {f: metrics(yc[fam == f], yi[fam == f], o["prob"][fam == f], o["level"][fam == f])
                              for f in np.unique(fam)},
        }

    def agg(model, part, key):
        v = [per_seed[s][model][part].get(key) for s in args.seeds]
        v = [x for x in v if x is not None]
        return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n_seeds": len(v)} if v else None

    summary = {m: {k: agg(m, part, k) for part, k in (("classification", "auroc"), ("classification", "balanced_accuracy"),
                                                    ("classification", "accuracy"), ("classification", "brier"),
                                                    ("intensity", "quadratic_weighted_kappa"), ("intensity", "mae"),
                                                    ("intensity", "exact_accuracy"), ("intensity", "within_one_accuracy"))}
               for m in ("mlp_biashead", "logistic_regression", "majority_mode")}
    s0 = args.seeds[0]
    ci = {m: bootstrap_ci(yc, yi, oof[s0][p], oof[s0][lv]) for m, p, lv in
          (("mlp_biashead", "prob", "level"), ("logistic_regression", "lr_prob", "lr_level"))}

    # ---- final checkpoint on Person 1 split ----
    tr, va, te = (np.where(lab.split == s)[0] for s in ("train", "val", "test"))
    Xtr, means = to_matrix([rows[i] for i in tr])
    Xva, _ = to_matrix([rows[i] for i in va], means)
    Xte, _ = to_matrix([rows[i] for i in te], means)
    (Xtr, Xva, Xte), (mu, sd) = standardise(Xtr, Xva, Xte)
    cfg = TrainConfig(seed=s0, hidden_dim=32, dropout=0.2, lr=1e-3, weight_decay=1e-3, batch_size=32,
                      max_epochs=args.max_epochs, patience=10, bias_names=list(BIAS_NAMES))
    model, hist = fit(Xtr, *bias_specific_targets(yc[tr], yi[tr], BIAS), Xva, *bias_specific_targets(yc[va], yi[va], BIAS), cfg)
    for h in hist:
        history.append({"bias": BIAS, "seed": s0, "fold": "person1_split_final", **h})
    pr = predict_arrays(model, torch.as_tensor(Xte, dtype=torch.float32))
    final = {"split_sizes": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
             "test_metrics": metrics(yc[te], yi[te], pr["cls_probs"][:, 2], pr["int_preds"][:, 2]),
             "note": "small test split; use the cross-validated estimates for performance claims"}
    ckpt = args.out_dir / f"checkpoint_{BIAS}_seed{s0}.pt"
    save_checkpoint(model, cfg, ckpt, extra={"feature_names": FEATURE_NAMES, "with_missing_indicators": True,
                                             "impute_means": means, "standardise_mu": mu.tolist(),
                                             "standardise_sd": sd.tolist(), "trained_bias_names": [BIAS], "bias": BIAS})
    write_json({"train_config": asdict(cfg), "seeds": args.seeds, "folds": args.folds,
                "n_features": int(Xtr.shape[1]), "feature_names": FEATURE_NAMES, "torch": torch.__version__},
               args.out_dir / "config.json")

    report["biases"][BIAS] = {
        "status": "trained",
        "task": "participant-level confirmation-bias label (alpha_CON > alpha_DIS) and 0-4 intensity",
        "inputs": "garcia parts 2+3 and CPC18 no-feedback choices only (label-defining feedback trials excluded)",
        "label_counts": counts,
        "families": {f: int((fam == f).sum()) for f in np.unique(fam)},
        "evaluation": f"participant-level stratified {args.folds}-fold CV x {len(args.seeds)} seeds; pooled out-of-fold",
        "cv_summary": summary,
        "cv_bootstrap_ci_seed%d" % s0: ci,
        "cv_per_seed": {str(k): v for k, v in per_seed.items()},
        "final_person1_split_model": final,
        "checkpoint": ckpt.name,
    }
    pd.DataFrame(history).to_csv(args.out_dir / "four_bias_confirmation_training_history.csv", index=False)
    write_json(report, args.out_dir / "three_bias_real_data_metrics.json")
    log.info("summary: %s", json.dumps(summary["mlp_biashead"]))
    return report


if __name__ == "__main__":
    main()
