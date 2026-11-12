"""
scripts/audit_psych101.py
=========================
Reproducible audit of the REAL Psych-101 dataset for cognitive-bias evidence.

Streams ``prompts_training.jsonl`` (marcelbinz/Psych-101 on Hugging Face),
and for EVERY experiment records:

* number of sessions / unique participants
* number of human choices (``<<...>>`` tokens)
* the first participant's instruction text (excerpt)
* counts of bias-relevant keywords in the transcripts
  (confidence, anchor/estimate, gain/loss framing, belief/evidence)

The output is a screening table only: a keyword hit is NOT evidence that a
bias can be measured.  Every candidate must be inspected by hand (see
``reports/person4/real_dataset_audit.md``).

Usage
-----
    python scripts/audit_psych101.py \
        --input data/psych101/prompts_training.jsonl \
        --output reports/person4/psych101_experiment_audit.csv
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

KEYWORDS: dict[str, re.Pattern] = {
    "confidence": re.compile(r"\bconfiden|\bhow (?:sure|certain)\b|\bcertainty\b", re.I),
    "anchor": re.compile(r"\banchor|\bhigher or lower than\b|\bmore or less than\b", re.I),
    "estimate": re.compile(r"\bestimate\b|\bhow many\b|\bpercentile\b", re.I),
    "framing": re.compile(r"\bframe|\bsaved\b|\bwill die\b|\blives\b|\bkeep\b.*\blose\b", re.I),
    "gain_loss": re.compile(r"\bgain|\blose\b|\bloss\b", re.I),
    "belief_evidence": re.compile(r"\bbelie|\bevidence\b|\bprobability that\b|\bhypothes", re.I),
}
CHOICE = re.compile(r"<<(.*?)>>")


def audit(path: Path, excerpt_chars: int = 1200) -> pd.DataFrame:
    sessions: dict[str, int] = defaultdict(int)
    participants: dict[str, set] = defaultdict(set)
    n_choices: dict[str, int] = defaultdict(int)
    kw_hits: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    excerpt: dict[str, str] = {}

    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            exp, pid, text = row["experiment"], row["participant"], row["text"]
            sessions[exp] += 1
            participants[exp].add(pid)
            n_choices[exp] += len(CHOICE.findall(text))
            for name, pat in KEYWORDS.items():
                if pat.search(text):
                    kw_hits[exp][name] += 1
            if exp not in excerpt:
                excerpt[exp] = text[:excerpt_chars].replace("\n", " \\n ")

    rows = []
    for exp in sorted(sessions):
        rec = {
            "experiment": exp,
            "n_sessions": sessions[exp],
            "n_participants": len(participants[exp]),
            "n_choices": n_choices[exp],
        }
        for name in KEYWORDS:
            rec[f"sessions_with_{name}"] = kw_hits[exp][name]
        rec["instruction_excerpt"] = excerpt[exp]
        rows.append(rec)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--input", type=Path, default=Path("data/psych101/prompts_training.jsonl"))
    ap.add_argument("--output", type=Path, default=Path("reports/person4/psych101_experiment_audit.csv"))
    args = ap.parse_args(argv)
    df = audit(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"{len(df)} experiments, {df['n_participants'].sum()} participant-experiment pairs, "
          f"{df['n_choices'].sum()} choices -> {args.output}")


if __name__ == "__main__":
    main()
