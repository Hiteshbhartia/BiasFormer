"""
scripts/build_bias_labels.py
============================
Runnable labeling pipeline: apply all four bias operationalizations to trial
data from Person 1's pipeline output (trials_structured.parquet) or to the
included synthetic sample data.

Usage
-----
# On Person 1's real output:
    python scripts/build_bias_labels.py --input output/trials_structured.parquet \\
        --output output/bias_labeled.parquet

# On synthetic demo data (no real data needed):
    python scripts/build_bias_labels.py --synthetic \\
        --output output/bias_labeled_synthetic.parquet

# With verbose labeling report:
    python scripts/build_bias_labels.py --synthetic --verbose

The output file contains all original columns plus:
    bias_anchoring, bias_framing, bias_confirmation, bias_overconfidence
    bias_anchoring_intensity, bias_framing_intensity,
    bias_confirmation_intensity, bias_overconfidence_intensity
    bias_label_source, bias_label_valid, bias_assessment_status,
    bias_label_reason
    (plus raw measurement columns where computed)

Scientific note
---------------
Bias labels are assigned ONLY when the experimental design supports the
operationalization. For the 7 selected Psych-101 experiments, all bias labels
will be NaN because the required condition columns (anchor, frame, etc.) are
not present in Person 1's output schema. This is the scientifically correct
behavior: we report "unassessable" rather than fabricating labels.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biasformer.bias_intensity import add_intensity_columns
from biasformer.bias_labels import (
    BIAS_LABEL_COLS,
    EXPERIMENT_CONDITION_METADATA,
    get_labeling_report,
    label_all_experiments,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
)
logger = logging.getLogger("build_bias_labels")

# ---------------------------------------------------------------------------
# Synthetic measurement columns injected by the labeling functions
# (when experiments have condition columns)
# ---------------------------------------------------------------------------

MEASUREMENT_COL_DEFAULTS = {
    "anchoring":     "anchoring_effect_raw",
    "framing":       "framing_effect_raw",
    "confirmation":  "confirmation_asymmetry_raw",
    "overconfidence": "overconfidence_gap_raw",
}


def _add_raw_measurements(df: pd.DataFrame) -> pd.DataFrame:
    """Compute and store raw continuous measurements per bias as separate columns.

    These are needed by add_intensity_columns(). For experiments that are
    unassessable, the columns will be NaN.

    This function is called AFTER label_all_experiments() so that the
    individual bias-specific metadata has already been applied.
    """
    from biasformer.bias_labels import (
        _compute_anchoring_effect,
        _safe_float,
        compute_confirmation_asymmetry,
        compute_framing_effect_group,
        compute_overconfidence_gap,
    )

    out = df.copy()
    # Initialize with NaN
    for col in MEASUREMENT_COL_DEFAULTS.values():
        out[col] = float("nan")

    # --- Anchoring: per-row ---
    if "anchor_value" in df.columns and "neutral_value" in df.columns and "decision_value" in df.columns:
        for idx, row in df.iterrows():
            a = _safe_float(row.get("anchor_value"))
            n = _safe_float(row.get("neutral_value"))
            d = _safe_float(row.get("decision_value"))
            effect = _compute_anchoring_effect(d, a, n) if (a is not None and n is not None and d is not None) else None
            if effect is not None:
                out.at[idx, "anchoring_effect_raw"] = abs(effect)

    # --- Framing: per-participant ---
    if "frame_condition" in df.columns and "risky_choice" in df.columns:
        for (exp, pid), group in df.groupby(["experiment", "participant"]):
            meta = EXPERIMENT_CONDITION_METADATA.get(str(exp), {})
            if meta.get("has_frame_condition", False):
                result = compute_framing_effect_group(
                    group["risky_choice"],
                    group["frame_condition"],
                    gain_label=meta.get("gain_frame_label", "gain"),
                    loss_label=meta.get("loss_frame_label", "loss"),
                )
                if result["valid"]:
                    out.loc[group.index, "framing_effect_raw"] = result["effect"]

    # --- Confirmation: per-participant ---
    if "evidence_direction" in df.columns and "belief_update" in df.columns:
        for (exp, pid), group in df.groupby(["experiment", "participant"]):
            meta = EXPERIMENT_CONDITION_METADATA.get(str(exp), {})
            if meta.get("has_evidence_conditions", False):
                es_col = meta.get("evidence_strength_col")
                es = group[es_col] if (es_col and es_col in group.columns) else None
                result = compute_confirmation_asymmetry(
                    group["belief_update"],
                    group["evidence_direction"],
                    evidence_strengths=es,
                )
                if result["valid"]:
                    out.loc[group.index, "confirmation_asymmetry_raw"] = result["asymmetry"]

    # --- Overconfidence: per-row ---
    if "stated_confidence" in df.columns and "correct" in df.columns:
        for idx, row in df.iterrows():
            gap = compute_overconfidence_gap(
                row.get("stated_confidence"),
                row.get("correct"),
            )
            if gap is not None:
                out.at[idx, "overconfidence_gap_raw"] = gap

    return out


def run_labeling(
    df: pd.DataFrame,
    output_path: Path,
    verbose: bool = False,
) -> pd.DataFrame:
    """Apply bias labeling pipeline to a trial DataFrame.

    Parameters
    ----------
    df:
        Trial-level DataFrame (Person 1's schema + optional condition columns).
    output_path:
        Where to save the labeled parquet file.
    verbose:
        If True, print the per-experiment bias label report.

    Returns
    -------
    Labeled DataFrame.
    """
    logger.info("Applying bias labels to %d trials across experiments: %s",
                len(df), df["experiment"].unique().tolist())

    # Apply all bias labels
    labeled = label_all_experiments(df)

    # Add raw measurements for intensity computation
    labeled = _add_raw_measurements(labeled)

    # Add intensity columns
    labeled = add_intensity_columns(labeled, measurement_cols=MEASUREMENT_COL_DEFAULTS)

    # Summary report
    report_df = get_labeling_report(labeled)
    if verbose:
        print("\nBias Label Report:")
        print(report_df.to_string(index=False))

    # Per-bias summary
    for col in BIAS_LABEL_COLS:
        n_total = len(labeled)
        n_labeled = int(labeled[col].notna().sum())
        n_pos = int((labeled[col] == 1.0).sum())
        n_neg = int((labeled[col] == 0.0).sum())
        n_unas = int(labeled[col].isna().sum())
        logger.info(
            "%-28s  total=%d  labeled=%d  pos=%d  neg=%d  unassessable=%d",
            col, n_total, n_labeled, n_pos, n_neg, n_unas,
        )

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_parquet(output_path, index=False)
    logger.info("Saved labeled dataset to %s", output_path)

    # Also save CSV-friendly version (drop list-type columns)
    list_cols = [c for c in labeled.columns if labeled[c].apply(lambda x: isinstance(x, list)).any()]
    csv_path = output_path.with_suffix(".csv")
    labeled.drop(columns=list_cols, errors="ignore").to_csv(csv_path, index=False)
    logger.info("Saved labeled CSV (without list columns) to %s", csv_path)

    return labeled


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build bias labels for BiasFormer trial data."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to Person 1's trials_structured.parquet (or .csv). "
             "Required unless --synthetic is set.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use the included synthetic sample data instead of real data.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output") / "bias_labeled.parquet",
        help="Output path for labeled parquet file.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-experiment bias label report.",
    )
    args = parser.parse_args(argv)

    if args.synthetic:
        sample_path = Path(__file__).resolve().parent.parent / "data" / "sample" / "synthetic_trials.csv"
        if not sample_path.exists():
            logger.error("Synthetic sample data not found at %s", sample_path)
            sys.exit(1)
        df = pd.read_csv(sample_path)
        logger.info("Loaded %d synthetic trial rows from %s", len(df), sample_path)
        if args.output == Path("output") / "bias_labeled.parquet":
            args.output = Path("output") / "bias_labeled_synthetic.parquet"
    elif args.input is not None:
        input_path = args.input
        if not input_path.exists():
            logger.error("Input file not found: %s", input_path)
            sys.exit(1)
        if input_path.suffix == ".parquet":
            df = pd.read_parquet(input_path)
        elif input_path.suffix == ".csv":
            df = pd.read_csv(input_path)
        else:
            logger.error("Unsupported file format: %s", input_path.suffix)
            sys.exit(1)
        logger.info("Loaded %d trials from %s", len(df), input_path)
    else:
        parser.error("Either --input or --synthetic must be specified.")
        return  # unreachable

    run_labeling(df, args.output, verbose=args.verbose)


if __name__ == "__main__":
    main()
