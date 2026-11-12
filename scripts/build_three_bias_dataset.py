"""
scripts/build_three_bias_dataset.py
===================================
Source evidence for build_four_bias_dataset.py: anchoring, framing and
confirmation bias (Person 4).

* Confirmation bias - participant labels from complete-feedback learning
  (garcia2023experiential exp1-4 learning phase, plonsky2018when CPC18),
  α_CON vs α_DIS (Palminteri et al. 2017), MAP fits, LR assessability test,
  parameter recovery, and a 4-learning-rate confirmation-vs-positivity check.
* Anchoring - incidental anchoring by the preceding response in
  zhu2020bayesian (randomised query order × 3 repetitions): population
  effect with lag-2 placebo and participant bootstrap; participant labels
  only if split-half reliability ≥ 0.5.
* Framing - reproducible evidence audit: no equivalent gain/loss frames;
  the ruggeri2022 frame-like items are deterministic; collsiöö2023's
  randomised numeric/verbal format is not a valence frame.

Outputs
-------
output/real_bias/confirmation_fits.csv, anchoring_participants.csv,
output/real_bias/three_bias_observations.parquet / .csv   (long format, one row per
    participant × bias with evidence, condition, method, assessability, reason, split)
reports/person4/three_bias_analysis.json

Usage:  python scripts/build_three_bias_dataset.py [--workers 8] [--skip-recovery]
        (~15-25 min on 8 CPU cores; the RL fits dominate)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from biasformer import psych101_anchoring as anch  # noqa: E402
from biasformer import psych101_confirmation as conf  # noqa: E402
from biasformer.bias_observations import observations_frame  # noqa: E402
from run_pipeline import RANDOM_SEED, TRAIN_FRAC, VAL_FRAC, participant_held_out_split  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("build_three_bias_dataset")

RUGGERI = "ruggeri2022globalizability/exp1.csv"
COLLSIOO = tuple(f"collsiöö2023MCPL/exp{i}.csv" for i in (1, 2, 3))
FRAME_WORDS = re.compile(r"\b(saved?|survive|die|dies|lives lost|will be lost|keep|retain)\b", re.I)
WANTED = set(conf.EXPERIMENTS) | set(anch.EXPERIMENTS) | {RUGGERI} | set(COLLSIOO)


def load(path: Path) -> tuple[pd.DataFrame, dict]:
    rows, frame_hits = [], Counter()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if FRAME_WORDS.search(r["text"].split("<<")[0]):  # instructions only
                frame_hits[r["experiment"]] += 1
            if r["experiment"] in WANTED:
                rows.append({"experiment": r["experiment"], "participant": str(r["participant"]), "text": r["text"]})
    return pd.DataFrame(rows), dict(frame_hits)


def splits_for(df: pd.DataFrame) -> dict:
    sp = participant_held_out_split(df[["experiment", "participant"]].drop_duplicates(), TRAIN_FRAC, VAL_FRAC, RANDOM_SEED)
    return {(e, p): name for name, d in sp.items() for e, p in zip(d["experiment"], d["participant"])}


def ruggeri_audit(s: pd.DataFrame) -> dict:
    pat = re.compile(r"You have the choice between (\w+) (.*?) \(press (\w)\) or (\w+) (.*?) \(press (\w)\)\. You press <<(\w)>>")
    by_verb = defaultdict(Counter)
    for t in s["text"]:
        for v1, a, k1, v2, b, k2, ch in pat.findall(t):
            by_verb[v1]["first" if ch == k1 else "second"] += 1
    out = {}
    for verb, c in by_verb.items():
        n = c["first"] + c["second"]
        out[verb] = {"n_responses": n, "share_first": c["first"] / n if n else None}
    return {"responses_by_item_verb": out,
            "interpretation": ("items worded 'wait'/'receive'/'reduce' have 0% or 100% first-option responses "
                               "(deterministic) - not free choices; 'paying' vs 'receiving' items differ in outcome "
                               "sign (gain vs loss), not in description of an equivalent outcome")}


def collsioo_audit(s: pd.DataFrame) -> dict:
    out = {}
    for e, g in s.groupby("experiment"):
        verbal = g["text"].str.contains("very little, a little, average").sum()
        numeric = g["text"].str.contains(r"take five values \(1, 2, 3, 4, 5\)").sum()
        out[e] = {"n": int(len(g)), "verbal_format": int(verbal), "numeric_format": int(numeric)}
    return {"by_experiment": out,
            "interpretation": ("randomised numeric vs verbal presentation of the same cue/criterion values: an "
                               "equivalent-information FORMAT manipulation, not a gain/loss or valence frame, and "
                               "the task has no risky choice; not used as framing")}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--psych101", type=Path, default=ROOT / "data/psych101/prompts_training.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/real_bias")
    ap.add_argument("--report-dir", type=Path, default=ROOT / "reports/person4")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--skip-recovery", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sessions, frame_hits = load(args.psych101)
    log.info("sessions: %s", sessions.groupby("experiment").size().to_dict())
    split_of = splits_for(sessions)
    analysis: dict = {"data_source": "real", "psych101_file": args.psych101.name}

    # ---------------- confirmation ----------------
    s_conf = sessions[sessions.experiment.isin(conf.EXPERIMENTS)].reset_index(drop=True)
    log.info("confirmation: fitting %d participants on %d workers", len(s_conf), args.workers)
    jobs = [(r.experiment, r.participant, r.text, i) for i, r in enumerate(s_conf.itertuples(index=False))]
    with ProcessPoolExecutor(args.workers) as ex:
        fits = pd.DataFrame(list(ex.map(conf.label_one, jobs, chunksize=4)))
    lab = fits[fits["bias_confirmation"].notna()]
    four = lab.dropna(subset=["alpha_f_pos"])
    conf_an = {
        "experiments": list(conf.EXPERIMENTS),
        "n_participants": int(len(fits)),
        "n_assessable": int(len(lab)),
        "by_experiment": {e: {"n": int(len(g)), "assessable": int(g["bias_confirmation"].notna().sum()),
                              "positive": int((g["bias_confirmation"] == 1).sum()),
                              "negative": int((g["bias_confirmation"] == 0).sum()),
                              "median_feedback_trials": float(g["n_feedback_trials"].median()),
                              "intensity_counts": {str(int(k)): int(v) for k, v in
                                                   g["bias_confirmation_intensity"].value_counts().sort_index().items()}}
                          for e, g in fits.groupby("experiment")},
        "median_params_assessable": {k: float(lab[k].median()) for k in ("alpha_con", "alpha_dis", "beta", "kappa", "asymmetry")},
        "share_alpha_at_bound": {"alpha_dis_lt_0.01": float((lab["alpha_dis"] < 0.01).mean()),
                                 "alpha_con_lt_0.01": float((lab["alpha_con"] < 0.01).mean()),
                                 "beta_gt_29": float((lab["beta"] > 29).mean())},
        "confirmation_vs_positivity_4alpha": conf.confirmation_vs_positivity(four) if len(four) >= 10 else None,
        "confirmation_vs_positivity_4alpha_by_family": {
            fam: conf.confirmation_vs_positivity(g) for fam, g in
            four.assign(fam=np.where(four.experiment.str.startswith("garcia"), "garcia2023", "cpc18")).groupby("fam")
            if len(g) >= 10},
    }
    if not args.skip_recovery and len(lab):
        log.info("confirmation: parameter recovery for %d participants", len(lab))
        texts = dict(zip(zip(s_conf.experiment, s_conf.participant), s_conf.text))
        rjobs = [(r.experiment, texts[(r.experiment, r.participant)], (r.alpha_con, r.alpha_dis, r.beta, r.kappa), 1000 + i)
                 for i, r in enumerate(lab.itertuples(index=False))]
        with ProcessPoolExecutor(args.workers) as ex:
            rec = pd.DataFrame(list(ex.map(conf.recover_one, rjobs, chunksize=4)))
        ta, ra = lab["asymmetry"].to_numpy(), rec["asymmetry_recovered"].to_numpy()
        ok = np.isfinite(ra)
        from scipy.stats import spearmanr
        conf_an["parameter_recovery"] = {
            "n_simulated": int(len(ta)),
            "n_recovered_learning_detected": int(rec["learning_detected_recovered"].sum()),
            "asymmetry_pearson_r": float(np.corrcoef(ta[ok], ra[ok])[0, 1]),
            "asymmetry_spearman_r": float(spearmanr(ta[ok], ra[ok]).statistic),
            "label_agreement": float(np.mean((ta[ok] > 0) == (ra[ok] > 0))),
            "intensity_exact_agreement": float(np.mean([conf.confirmation_asymmetry_to_intensity(a) ==
                                                        conf.confirmation_asymmetry_to_intensity(b)
                                                        for a, b in zip(ta[ok], ra[ok])])),
            "by_family": {fam: {"n": int(m.sum()),
                                "asymmetry_pearson_r": float(np.corrcoef(ta[ok & m], ra[ok & m])[0, 1]) if (ok & m).sum() > 2 else None,
                                "label_agreement": float(np.mean((ta[ok & m] > 0) == (ra[ok & m] > 0))) if (ok & m).any() else None}
                          for fam, m in (("garcia2023", lab.experiment.str.startswith("garcia").to_numpy()),
                                         ("cpc18", (lab.experiment == conf.CPC18).to_numpy()))},
        }
    analysis["confirmation"] = conf_an
    fits.assign(split=[split_of[(e, p)] for e, p in zip(fits.experiment, fits.participant)]).to_csv(
        args.out_dir / "confirmation_fits.csv", index=False)

    # ---------------- anchoring ----------------
    log.info("anchoring: incidental-anchor analysis")
    s_an = sessions[sessions.experiment.isin(anch.EXPERIMENTS)].reset_index(drop=True)
    pt = anch.participant_table(s_an)
    rel = anch.reliability(pt)
    analysis["anchoring"] = {
        "experiments": list(anch.EXPERIMENTS),
        "n_participants": int(len(pt)),
        "n_responses": int(pt["n_responses"].sum()),
        "n_unrelated_lag1_transitions": int(pt["n_unrelated_transitions"].sum()),
        "distinct_opening_sequences": {e: int(g["text"].map(lambda t: t.split("<<")[0][-300:]).nunique())
                                       for e, g in s_an.groupby("experiment")},
        "population_effect": anch.population_effect(pt, n_boot=args.n_boot),
        "participant_reliability": rel,
        "participant_slope_lag1": {"median": float(pt["anchoring_slope_lag1"].median()),
                                   "share_positive": float((pt["anchoring_slope_lag1"] > 0).mean())},
    }
    pt.drop(columns=["_seq"]).assign(split=[split_of[(e, p)] for e, p in zip(pt.experiment, pt.participant)]).to_csv(
        args.out_dir / "anchoring_participants.csv", index=False)

    # ---------------- framing ----------------
    log.info("framing: evidence audit")
    analysis["framing"] = {
        "instruction_frame_word_hits": frame_hits,
        "ruggeri2022": ruggeri_audit(sessions[sessions.experiment == RUGGERI]),
        "collsioo2023": collsioo_audit(sessions[sessions.experiment.isin(COLLSIOO)]),
        "decision": "unsupported at individual and population level: no equivalent-outcome frame manipulation",
    }

    # ---------------- observations (long format) ----------------
    log.info("building observation table")
    obs = observations_frame(fits, pt, anchoring_released=bool(rel.get("individual_labels_released")),
                             framing_experiments=[RUGGERI, *COLLSIOO])
    obs["split"] = [split_of.get((e, p)) for e, p in zip(obs.experiment_id, obs.participant_id)]
    obs.to_parquet(args.out_dir / "three_bias_observations.parquet", index=False)
    obs.to_csv(args.out_dir / "three_bias_observations.csv", index=False)
    analysis["observation_table"] = {
        "n_rows": int(len(obs)),
        "by_bias": {b: {"rows": int(len(g)), "assessable": int(g["assessable"].sum()),
                        "positive": int((g["label"] == 1).sum()), "negative": int((g["label"] == 0).sum())}
                    for b, g in obs.groupby("bias")},
    }

    def _clean(x):
        if isinstance(x, dict):
            return {str(k): _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        return x

    (args.report_dir / "three_bias_analysis.json").write_text(json.dumps(_clean(analysis), indent=2, allow_nan=False),
                                                              encoding="utf-8")
    log.info("done")
    return analysis


if __name__ == "__main__":
    main()
