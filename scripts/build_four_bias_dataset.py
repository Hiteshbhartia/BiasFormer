"""Build the active four-bias dataset from validated participant evidence.

Run build_real_bias_dataset.py and build_three_bias_dataset.py first when the
source tables are absent. This builder reuses their validated fits and splits;
it never refits labels or turns missing observations into negative targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from biasformer.bias_observations import make_observation
from biasformer.bias_registry import FEASIBILITY_COLUMNS, feasibility_rows, intensity_documentation
from biasformer.bias_schema import BIAS_NAMES, INTENSITY_COLUMNS, LABEL_COLUMNS
from run_pipeline import RANDOM_SEED, TRAIN_FRAC, VAL_FRAC, participant_held_out_split


def validate_observations(obs: pd.DataFrame) -> None:
    if not set(obs.bias).issubset(BIAS_NAMES):
        raise ValueError("Observation table contains an out-of-scope bias")
    if obs.duplicated(["experiment_id", "participant_id", "decision_id", "bias"]).any():
        raise ValueError("Duplicate observation")
    for row in obs.itertuples(index=False):
        if row.assessable:
            if row.label not in (0, 1) or row.intensity not in range(5):
                raise ValueError("Invalid assessable target")
            if (row.label == 1) != (row.intensity >= 1):
                raise ValueError("Label/intensity disagreement")
        elif not (pd.isna(row.label) and pd.isna(row.intensity)):
            raise ValueError("Unassessable targets must both be NaN")
    actual = obs[obs.participant_id != "*"]
    if actual.groupby(["experiment_id", "participant_id"]).split.nunique().gt(1).any():
        raise ValueError("Participant leakage between splits")
    if not actual.split.isin(["train", "val", "test"]).all():
        raise ValueError("Every participant needs a held-out split")


def build_tables(participants: pd.DataFrame, observations: pd.DataFrame):
    """Pure assembly; source features are deliberately excluded from targets."""
    obs = observations.copy()
    if obs.assessable.dtype != bool:
        obs["assessable"] = obs.assessable.map({"True": True, "False": False, True: True, False: False})
    obs["participant_id"] = obs.participant_id.astype(str)
    if "split" not in obs:
        obs["split"] = None
    added = []
    for r in participants.itertuples(index=False):
        ok = pd.notna(r.bias_overconfidence)
        added.append({**make_observation(
            participant_id=str(r.participant), experiment_id=r.experiment, decision_id="grammar_test",
            bias="overconfidence", label=float(r.bias_overconfidence) if ok else np.nan,
            intensity=float(r.bias_overconfidence_intensity) if ok else np.nan,
            evidence=f"normalized_score_gap={r.overconfidence_gap_raw}",
            condition="20-item grammar test; post-test self-estimate versus official answer key",
            method="biasformer.psych101_overconfidence", assessable=bool(ok),
            reason=r.bias_label_reason, level="individual"), "split": getattr(r, "split", None)})
    obs = pd.concat([obs, pd.DataFrame(added)], ignore_index=True)
    people = obs[obs.participant_id != "*"][["experiment_id", "participant_id"]].drop_duplicates()
    # Fallback for newly built source tables; preserve all existing source splits.
    if obs.loc[obs.participant_id != "*", "split"].isna().any():
        source = people.rename(columns={"experiment_id": "experiment", "participant_id": "participant"})
        splits = participant_held_out_split(source, TRAIN_FRAC, VAL_FRAC, RANDOM_SEED)
        mapping = {(r.experiment, str(r.participant)): name for name, group in splits.items()
                   for r in group.itertuples(index=False)}
        obs["split"] = [s if pd.notna(s) else mapping.get((e, p)) for s, e, p in
                        zip(obs.split, obs.experiment_id, obs.participant_id)]
    validate_observations(obs)
    records = []
    for (experiment, participant), group in obs[obs.participant_id != "*"].groupby(
            ["experiment_id", "participant_id"], sort=True):
        rec = dict(experiment=experiment, participant=participant, split=group.split.iloc[0])
        for name in BIAS_NAMES:
            rows = group[group.bias == name]
            if len(rows) > 1:
                raise ValueError("Multiple decision units require an explicit aggregation rule")
            row = rows.iloc[0] if len(rows) else None
            rec[f"bias_{name}"] = row.label if row is not None else np.nan
            rec[f"bias_{name}_intensity"] = row.intensity if row is not None else np.nan
            rec[f"reason_{name}"] = row.reason if row is not None else "not_measured_in_this_experiment"
            rec[f"evidence_{name}"] = row.evidence if row is not None else ""
        rec["data_source"] = "real"
        rec["label_provenance"] = "validated source tables; evidence columns are targets/provenance, never model inputs"
        records.append(rec)
    wide = pd.DataFrame(records)
    targets = [c for name in BIAS_NAMES for c in (f"bias_{name}", f"bias_{name}_intensity")]
    wide = wide[["experiment", "participant", "split", *targets] +
                [c for c in wide if c not in {"experiment", "participant", "split", *targets}]]
    return wide, obs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "output/real_bias")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/person4")
    args = parser.parse_args(argv)
    out = args.out_dir or args.data_dir
    sources = [args.data_dir / "jansen_overconfidence_participants.parquet",
               args.data_dir / "three_bias_observations.csv"]
    for source in sources:
        if not source.exists():
            raise FileNotFoundError(f"{source}: build the validated source tables first")
    participants = pd.read_parquet(sources[0])
    observations = pd.read_csv(sources[1], dtype={"participant_id": str}, keep_default_na=True)
    wide, obs = build_tables(participants, observations)
    out.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    wide.to_csv(out / "bias_labels_all.csv", index=False)
    wide.to_parquet(out / "bias_labels_all.parquet", index=False)
    obs.to_csv(out / "four_bias_observations.csv", index=False)
    obs.to_parquet(out / "four_bias_observations.parquet", index=False)
    report = dict(bias_names=list(BIAS_NAMES), n_participants=len(wide), n_observations=len(obs),
                  dataset_columns=list(wide), split_method="preserved source participant splits; Person 1 fallback",
                  sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  label_counts={b: dict(assessable=int(wide[f"bias_{b}"].notna().sum()),
                                       positive=int(wide[f"bias_{b}"].eq(1).sum()),
                                       negative=int(wide[f"bias_{b}"].eq(0).sum())) for b in BIAS_NAMES},
                  framing_audit_rows=int(obs.participant_id.eq("*").sum()),
                  model_inputs="use separate feature builders; target/evidence columns are forbidden inputs")
    (args.report_dir / "four_bias_dataset_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(feasibility_rows(), columns=FEASIBILITY_COLUMNS).to_csv(args.report_dir / "bias_feasibility_matrix.csv", index=False)
    pd.DataFrame(intensity_documentation()).to_csv(args.report_dir / "intensity_scale_definitions.csv", index=False)
    print(json.dumps({"n_participants": len(wide), "label_counts": report["label_counts"]}))
    return report


if __name__ == "__main__":
    main()
