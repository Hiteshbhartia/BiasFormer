"""
scripts/build_expanded_bias_dataset.py
======================================
Build the EXPANDED real-data bias label set from Psych-101 and write the
evidence used to accept or reject each bias.

Biases with real labels (see biasformer/bias_registry.py):
    overconfidence      jansen2021dunningkruger/exp1.csv   (built by build_real_bias_dataset.py)
    optimism            lefebvre2017behavioural/exp1+exp2  (asymmetric RL fit + perseveration)
    conjunction_fallacy zhu2020bayesian/exp1+exp2          (extension-rule excess)
Population-level analysis only:
    recency             wulff2018sampling/exp1.csv

Outputs
-------
output/real_bias/bias_labels_all.parquet / .csv   one row per (experiment, participant):
    split, bias_<b>, bias_<b>_intensity for all EXTENDED_BIAS_NAMES (NaN = not
    measured / unassessable), <b>_raw measurement, bias_label_reason
output/real_bias/optimism_fits.csv, conjunction_measures.csv, recency_participants.csv
reports/person4/expanded_bias_analysis.json      counts, distributions, reliability,
                                                 parameter recovery, sensitivity, recency effect
reports/person4/bias_feasibility_matrix.csv
reports/person4/intensity_scale_definitions.csv

Usage
-----
    python scripts/build_expanded_bias_dataset.py            # ~6 min on CPU (RL fits)
    python scripts/build_expanded_bias_dataset.py --skip-recovery
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from biasformer import psych101_asymmetric_learning as opt  # noqa: E402
from biasformer import psych101_conjunction as conj  # noqa: E402
from biasformer import psych101_recency as rec  # noqa: E402
from biasformer.bias_registry import (  # noqa: E402
    EXTENDED_BIAS_NAMES,
    FEASIBILITY_COLUMNS,
    REGISTRY,
    feasibility_rows,
    intensity_documentation,
)
from run_pipeline import RANDOM_SEED, TRAIN_FRAC, VAL_FRAC, participant_held_out_split  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("build_expanded_bias_dataset")

WANTED = set(opt.EXPERIMENTS) | set(conj.EXPERIMENTS) | {rec.EXPERIMENT}


def load_sessions(path: Path) -> pd.DataFrame:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)  # malformed file → JSONDecodeError (incomplete download)
            if r["experiment"] in WANTED:
                rows.append({"experiment": r["experiment"], "participant": str(r["participant"]), "text": r["text"]})
    return pd.DataFrame(rows)


def assign_splits(df: pd.DataFrame) -> pd.Series:
    """Person 1's participant-held-out split, applied per experiment."""
    sp = participant_held_out_split(df[["experiment", "participant"]], TRAIN_FRAC, VAL_FRAC, RANDOM_SEED)
    m = {(e, p): name for name, d in sp.items() for e, p in zip(d["experiment"], d["participant"])}
    return pd.Series([m[(e, p)] for e, p in zip(df["experiment"], df["participant"])], index=df.index)


def distribution(df: pd.DataFrame, bias: str) -> dict:
    lab, inten = df[f"bias_{bias}"], df[f"bias_{bias}_intensity"]
    return {
        "n_rows": int(len(df)),
        "n_labeled": int(lab.notna().sum()),
        "n_unassessable": int(lab.isna().sum()),
        "n_positive": int((lab == 1).sum()),
        "n_negative": int((lab == 0).sum()),
        "intensity_counts": {str(int(k)): int(v) for k, v in inten.value_counts().sort_index().items()},
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--psych101", type=Path, default=ROOT / "data/psych101/prompts_training.jsonl")
    ap.add_argument("--overconfidence", type=Path,
                    default=ROOT / "output/real_bias/jansen_overconfidence_participants.parquet")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/real_bias")
    ap.add_argument("--report-dir", type=Path, default=ROOT / "reports/person4")
    ap.add_argument("--skip-recovery", action="store_true")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    if not args.overconfidence.exists():
        log.info("overconfidence table missing - building it first")
        import build_real_bias_dataset
        build_real_bias_dataset.main(["--psych101", str(args.psych101), "--out-dir", str(args.out_dir), "--skip-hash"])

    log.info("loading sessions for %s", sorted(WANTED))
    sessions = load_sessions(args.psych101)
    log.info("  %s", sessions.groupby("experiment").size().to_dict())
    analysis: dict = {"data_source": "real", "psych101_file": args.psych101.name}

    # ---------------- optimism ----------------
    log.info("optimism: fitting asymmetric RL (with perseveration) per participant")
    s_opt = sessions[sessions.experiment.isin(opt.EXPERIMENTS)].reset_index(drop=True)
    o = opt.label_participants(s_opt)
    log.info("optimism: sensitivity fit without perseveration")
    no_k = [opt.fit_participant(opt.parse_transcript(t, e), seed=i, with_stickiness=False)
            for i, (e, t) in enumerate(zip(s_opt.experiment, s_opt.text))]
    o["asymmetry_no_stickiness"] = [f["asymmetry"] if f["learning_detected"] else np.nan for f in no_k]
    both = o["bias_optimism"].notna() & o["asymmetry_no_stickiness"].notna()
    analysis["optimism"] = {
        "experiments": list(opt.EXPERIMENTS),
        "n_participants": int(len(o)),
        "n_learning_detected": int(o["learning_detected"].sum()),
        "median_params_assessable": {k: float(o.loc[o.bias_optimism.notna(), k].median())
                                     for k in ("alpha_pos", "alpha_neg", "beta", "kappa", "asymmetry")},
        "n_pessimistic_asymmetry_lt_0": int((o.loc[o.bias_optimism.notna(), "asymmetry"] < 0).sum()),
        "by_experiment": {e: distribution(g.assign(), "optimism") for e, g in o.groupby("experiment")},
        "sensitivity_without_perseveration": {
            "n_compared": int(both.sum()),
            "positive_rate_with_kappa": float((o.loc[both, "asymmetry"] > 0).mean()),
            "positive_rate_without_kappa": float((o.loc[both, "asymmetry_no_stickiness"] > 0).mean()),
            "median_asymmetry_with_kappa": float(o.loc[both, "asymmetry"].median()),
            "median_asymmetry_without_kappa": float(o.loc[both, "asymmetry_no_stickiness"].median()),
        },
    }
    if not args.skip_recovery:
        log.info("optimism: parameter recovery")
        analysis["optimism"]["parameter_recovery"] = opt.parameter_recovery(o, s_opt)
    o.to_csv(args.out_dir / "optimism_fits.csv", index=False)

    # ---------------- conjunction fallacy ----------------
    log.info("conjunction fallacy: measuring")
    c = conj.label_participants(sessions[sessions.experiment.isin(conj.EXPERIMENTS)].reset_index(drop=True))
    analysis["conjunction_fallacy"] = {
        "experiments": list(conj.EXPERIMENTS),
        "n_participants": int(len(c)),
        "tests_per_participant": {str(k): int(v) for k, v in c["n_tests"].value_counts().items()},
        "mean_extension_excess": float(c["extension_excess_raw"].mean()),
        "mean_conjunction_excess": float(c["mean_conjunction_excess"].mean()),
        "mean_disjunction_excess": float(c["mean_disjunction_excess"].mean()),
        "mean_violation_rate": float(c["violation_rate"].mean()),
        "repetition_reliability": conj.repetition_reliability(c),
        "by_experiment": {e: distribution(g, "conjunction_fallacy") for e, g in c.groupby("experiment")},
    }
    c.to_csv(args.out_dir / "conjunction_measures.csv", index=False)

    # ---------------- recency (population only) ----------------
    log.info("recency: classifying sampling problems")
    r = rec.participant_sequences(sessions[sessions.experiment == rec.EXPERIMENT].reset_index(drop=True))
    analysis["recency"] = {
        "experiment": rec.EXPERIMENT,
        "n_participants": int(len(r)),
        "n_problems": int(r["n_problems"].sum()),
        "n_unusable_problems": int(r["n_unusable"].sum()),
        "population_effect": rec.population_effect(r),
        "split_half_reliability": [rec.split_half_reliability(r, m) for m in (6, 8, 10, 16)],
        "decision": "population-level only: participant labels not released (reliability too low)",
    }
    r.drop(columns=["discordant_sequence"]).to_csv(args.out_dir / "recency_participants.csv", index=False)

    # ---------------- combined label table ----------------
    log.info("combining labels + Person 1 splits")
    oc = pd.read_parquet(args.overconfidence)
    parts = [
        oc[["experiment", "participant", "bias_overconfidence", "bias_overconfidence_intensity",
            "overconfidence_gap_raw", "bias_label_reason"]].rename(columns={"bias_label_reason": "reason_overconfidence"}),
        o[["experiment", "participant", "bias_optimism", "bias_optimism_intensity", "asymmetry",
           "bias_optimism_reason"]].rename(columns={"asymmetry": "optimism_asymmetry_raw",
                                                    "bias_optimism_reason": "reason_optimism"}),
        c[["experiment", "participant", "bias_conjunction_fallacy", "bias_conjunction_fallacy_intensity",
           "extension_excess_raw", "bias_conjunction_fallacy_reason"]].rename(
            columns={"extension_excess_raw": "conjunction_excess_raw",
                     "bias_conjunction_fallacy_reason": "reason_conjunction_fallacy"}),
    ]
    allp = pd.concat(parts, ignore_index=True)
    for b in EXTENDED_BIAS_NAMES:
        for col in (f"bias_{b}", f"bias_{b}_intensity"):
            if col not in allp:
                allp[col] = np.nan
    reason_cols = [col for col in allp.columns if col.startswith("reason_")]
    allp["bias_label_reason"] = allp[reason_cols].apply(lambda row: " | ".join(str(v) for v in row if isinstance(v, str)), axis=1)
    allp = allp.drop(columns=reason_cols)
    label_cols = [f"bias_{b}" for b in EXTENDED_BIAS_NAMES]
    allp["bias_label_valid"] = allp[label_cols].notna().any(axis=1)
    allp["bias_label_source"] = np.where(allp["bias_label_valid"], "operationalized", "unassessable")
    allp["split"] = assign_splits(allp)
    # consistency: label 1 ⇔ intensity ≥ 1, NaN together
    for b in EXTENDED_BIAS_NAMES:
        lab, inten = allp[f"bias_{b}"], allp[f"bias_{b}_intensity"]
        assert (lab.isna() == inten.isna()).all(), b
        assert ((lab == 1) == (inten >= 1)).all(), b
    order = ["experiment", "participant", "split"] + [x for b in EXTENDED_BIAS_NAMES for x in (f"bias_{b}", f"bias_{b}_intensity")]
    allp = allp[order + [col for col in allp.columns if col not in order]]
    allp.to_parquet(args.out_dir / "bias_labels_all.parquet", index=False)
    allp.to_csv(args.out_dir / "bias_labels_all.csv", index=False)

    analysis["combined_label_table"] = {
        "bias_names": EXTENDED_BIAS_NAMES,
        "n_rows": int(len(allp)),
        "split_method": "run_pipeline.participant_held_out_split per experiment",
        "split_params": {"train_frac": TRAIN_FRAC, "val_frac": VAL_FRAC, "seed": RANDOM_SEED},
        "per_bias_per_split": {b: {s: distribution(allp[allp.split == s], b) for s in ("train", "val", "test")}
                               for b in EXTENDED_BIAS_NAMES},
    }
    analysis["registry"] = {b: {"status": s.status, "experiments": list(s.experiments), "unit": s.unit,
                                "thresholds": list(s.thresholds)} for b, s in REGISTRY.items()}

    pd.DataFrame(feasibility_rows(), columns=FEASIBILITY_COLUMNS).to_csv(
        args.report_dir / "bias_feasibility_matrix.csv", index=False)
    pd.DataFrame(intensity_documentation()).to_csv(args.report_dir / "intensity_scale_definitions.csv", index=False)

    def _clean(x):
        if isinstance(x, dict):
            return {k: _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        return x

    (args.report_dir / "expanded_bias_analysis.json").write_text(
        json.dumps(_clean(analysis), indent=2, allow_nan=False), encoding="utf-8")
    log.info("done")
    return analysis


if __name__ == "__main__":
    main()
