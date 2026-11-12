"""
scripts/build_real_bias_dataset.py
==================================
REAL-DATA Person 4 pipeline: Psych-101 → bias labels + intensity with
provenance, leakage checks and participant-held-out splits.

This source builder validates overconfidence in ``jansen2021dunningkruger/exp1.csv``.
The unified four-bias dataset is assembled by build_four_bias_dataset.py;
confirmation evidence is generated separately by build_three_bias_dataset.py.

Steps
-----
1. Stream ``prompts_training.jsonl`` and keep Jansen sessions (file order).
2. Load the official answer key from the authors' Qualtrics file and verify
   that it reproduces the authors' score SC0 for every OSF row (hard fail
   otherwise).
3. Parse transcripts → trial table (20 answers) + participant table
   (8 self-assessments, actual score, labels, intensity, provenance).
4. Cross-check every Psych-101 participant against the OSF data by exact
   28-field fingerprint and score equality (reported, hard fail on mismatch).
5. Assign train/val/test with Person 1's ``participant_held_out_split``
   (run_pipeline.py: 0.8/0.1/0.1, seed 42, split within experiment by
   participant) so Person 4 splits agree with the rest of the team.
6. Leakage check: model feature columns must not include self-reports,
   scores, measurements or labels.
7. Save parquet/CSV + a JSON manifest (input hashes, counts, distributions).

Usage
-----
    python scripts/build_real_bias_dataset.py
    python scripts/build_real_bias_dataset.py --psych101 data/psych101/prompts_training.jsonl \
        --jansen-dir data/external/jansen2021 --out-dir output/real_bias
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biasformer.bias_labels import BIAS_INTENSITY_COLS, BIAS_LABEL_COLS  # noqa: E402
from biasformer.psych101_overconfidence import (  # noqa: E402
    EXPERIMENT,
    N_QUESTIONS,
    SELF_REPORT_FIELDS,
    build_participant_table,
    link_to_osf,
    load_answer_key_from_qsf,
    validate_key_against_osf,
)
from run_pipeline import RANDOM_SEED, TRAIN_FRAC, VAL_FRAC, participant_held_out_split  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("build_real_bias_dataset")

#: Model input columns: the participant's 20 chosen options (index into the
#: official option list).  Self-reports, scores and labels are excluded.
FEATURE_COLS = [f"answer_q{q:02d}" for q in range(1, N_QUESTIONS + 1)]
FORBIDDEN_FEATURE_COLS = (
    set(SELF_REPORT_FIELDS)
    | set(BIAS_LABEL_COLS)
    | set(BIAS_INTENSITY_COLS)
    | {"actual_score", "actual_percentile", "overconfidence_gap_raw",
       "overestimation_pre_raw", "overplacement_post_raw", "n_answered"}
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sessions(psych101: Path, experiment: str) -> tuple[pd.DataFrame, dict]:
    rows, n_lines, n_bad = [], 0, 0
    with psych101.open(encoding="utf-8") as fh:
        for line in fh:
            n_lines += 1
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            if r["experiment"] == experiment:
                rows.append({"experiment": r["experiment"], "participant": str(r["participant"]), "text": r["text"]})
    if n_bad:
        raise RuntimeError(
            f"{n_bad} malformed JSON line(s) in {psych101} - the file is probably an incomplete download. "
            "Run scripts/download_real_data.py."
        )
    return pd.DataFrame(rows), {"n_lines": n_lines}


def check_no_leakage(feature_cols: list[str]) -> None:
    overlap = set(feature_cols) & FORBIDDEN_FEATURE_COLS
    if overlap:
        raise AssertionError(f"label leakage: feature columns include {sorted(overlap)}")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--psych101", type=Path, default=ROOT / "data/psych101/prompts_training.jsonl")
    ap.add_argument("--jansen-dir", type=Path, default=ROOT / "data/external/jansen2021")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/real_bias")
    ap.add_argument("--skip-hash", action="store_true", help="skip SHA-256 of the 859 MB input")
    args = ap.parse_args(argv)

    qsf = args.jansen_dir / "Grammar_SA_MTurk_-_attchecks.qsf"
    osf_csv = args.jansen_dir / "GrammarData_deidentified.csv"
    for p in (args.psych101, qsf, osf_csv):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found - run: python scripts/download_real_data.py")

    log.info("1/7 loading %s sessions from %s", EXPERIMENT, args.psych101)
    sessions, file_info = load_sessions(args.psych101, EXPERIMENT)
    log.info("    %d sessions (%d unique participants)", len(sessions), sessions["participant"].nunique())

    log.info("2/7 loading + validating official answer key")
    key = load_answer_key_from_qsf(qsf)
    key_check = validate_key_against_osf(key, osf_csv)
    if key_check["agreement_rate"] != 1.0:
        raise RuntimeError(f"answer key does not reproduce SC0: {key_check}")
    log.info("    key reproduces SC0 for %d/%d OSF rows", key_check["n_exact_agreement"], key_check["n_rows"])

    log.info("3/7 parsing transcripts + labeling")
    participants, trials = build_participant_table(sessions, key)

    log.info("4/7 cross-checking against OSF data")
    link = link_to_osf(participants, osf_csv, key)
    if link["n_unmatched"] or link["n_linked_with_score_equal_SC0"] != link["n_linked_exact_fingerprint"]:
        raise RuntimeError(f"OSF cross-check failed: {link}")
    log.info("    %s", link)

    log.info("5/7 participant-held-out split (Person 1 function, %.1f/%.1f/%.1f, seed %d)",
             TRAIN_FRAC, VAL_FRAC, 1 - TRAIN_FRAC - VAL_FRAC, RANDOM_SEED)
    splits = participant_held_out_split(participants[["experiment", "participant"]], TRAIN_FRAC, VAL_FRAC, RANDOM_SEED)
    split_of = {pid: name for name, df in splits.items() for pid in df["participant"]}
    participants["split"] = participants["participant"].map(split_of)
    trials["split"] = trials["participant"].map(split_of)
    assert participants["split"].notna().all()
    sets = {n: set(participants.loc[participants.split == n, "participant"]) for n in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])

    log.info("6/7 leakage check")
    check_no_leakage(FEATURE_COLS)

    log.info("7/7 saving")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    participants.to_parquet(args.out_dir / "jansen_overconfidence_participants.parquet", index=False)
    participants.to_csv(args.out_dir / "jansen_overconfidence_participants.csv", index=False)
    trials.to_parquet(args.out_dir / "jansen_trials.parquet", index=False)

    def dist(df: pd.DataFrame) -> dict:
        return {
            "n_participants": int(len(df)),
            "n_labeled_overconfidence": int(df["bias_overconfidence"].notna().sum()),
            "n_positive": int((df["bias_overconfidence"] == 1).sum()),
            "n_negative": int((df["bias_overconfidence"] == 0).sum()),
            "intensity_counts": {str(int(k)): int(v) for k, v in
                                 df["bias_overconfidence_intensity"].value_counts().sort_index().items()},
            "mean_actual_score": float(df["actual_score"].mean()),
            "mean_post_estimate": float(df["abs_post"].mean()),
            "mean_gap": float(df["overconfidence_gap_raw"].mean()),
        }

    manifest = {
        "data_source": "real",
        "experiment": EXPERIMENT,
        "inputs": {
            "psych101_jsonl": str(args.psych101.relative_to(ROOT)) if args.psych101.is_relative_to(ROOT) else str(args.psych101),
            "psych101_sha256": None if args.skip_hash else sha256(args.psych101),
            "psych101_lines": file_info["n_lines"],
            "osf_csv_sha256": sha256(osf_csv),
            "qsf_sha256": sha256(qsf),
        },
        "answer_key_validation": key_check,
        "osf_cross_check": link,
        "parse_issue_participants": int((participants["parse_issues"] != "").sum()),
        "split_method": "run_pipeline.participant_held_out_split",
        "split_params": {"train_frac": TRAIN_FRAC, "val_frac": VAL_FRAC, "seed": RANDOM_SEED},
        "feature_cols": FEATURE_COLS,
        "excluded_from_features": sorted(FORBIDDEN_FEATURE_COLS),
        "label_distribution": {"all": dist(participants),
                               **{n: dist(participants[participants.split == n]) for n in ("train", "val", "test")}},
        "biases_assessable": {"overconfidence": True, "anchoring": False, "framing": False, "confirmation": False},
        "outputs": ["jansen_overconfidence_participants.parquet", "jansen_overconfidence_participants.csv",
                    "jansen_trials.parquet", "manifest.json"],
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("done -> %s", args.out_dir)
    return manifest


if __name__ == "__main__":
    main()
