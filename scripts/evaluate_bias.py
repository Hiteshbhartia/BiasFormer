"""
scripts/evaluate_bias.py
========================
Standalone evaluation and reporting script.

Usage
-----
# Evaluate model predictions against ground-truth labels:
    python scripts/evaluate_bias.py \\
        --true output/bias_labeled_synthetic.parquet \\
        --pred-cls output/predicted_cls.csv \\
        --pred-int output/predicted_int.csv \\
        --data-source synthetic \\
        --output-dir output/evaluation

# If both true labels and predicted labels are in the same file:
    python scripts/evaluate_bias.py \\
        --true output/bias_labeled_with_preds.parquet \\
        --data-source synthetic

Prediction column naming convention
------------------------------------
Classification predictions: bias_anchoring, bias_framing, etc.
    (same names as ground truth; 0/1 binary)
Intensity predictions: bias_anchoring_intensity, bias_framing_intensity, etc.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biasformer.bias_labels import BIAS_INTENSITY_COLS, BIAS_LABEL_COLS
from biasformer.bias_metrics import (
    full_evaluation_report,
    print_evaluation_report,
    report_to_dataframes,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
)
logger = logging.getLogger("evaluate_bias")


def _load_df(path: Path) -> pd.DataFrame:
    """Load a DataFrame from parquet or CSV."""
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    elif path.suffix == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported format: {path.suffix}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate BiasFormer bias predictions."
    )
    parser.add_argument(
        "--true",
        type=Path,
        required=True,
        help="Path to file with ground-truth bias label columns.",
    )
    parser.add_argument(
        "--pred-cls",
        type=Path,
        default=None,
        help="Path to file with predicted classification columns (0/1). "
             "If None, uses --true file (columns must be present).",
    )
    parser.add_argument(
        "--pred-int",
        type=Path,
        default=None,
        help="Path to file with predicted intensity columns (0-4). "
             "If None, uses --true file.",
    )
    parser.add_argument(
        "--data-source",
        choices=["synthetic", "real", "unknown"],
        default="unknown",
        help="Type of data being evaluated (affects report wording).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output") / "evaluation",
        help="Directory to save evaluation outputs.",
    )
    args = parser.parse_args(argv)

    # Load ground truth
    true_df = _load_df(args.true)
    logger.info("Loaded ground-truth data: %d rows from %s", len(true_df), args.true)

    # Load or reuse predictions
    pred_cls_df = _load_df(args.pred_cls) if args.pred_cls else true_df
    pred_int_df = _load_df(args.pred_int) if args.pred_int else true_df

    if len(pred_cls_df) != len(true_df):
        logger.error(
            "Row count mismatch: true=%d, pred_cls=%d", len(true_df), len(pred_cls_df)
        )
        sys.exit(1)

    # Check which bias columns exist
    available_cls = [c for c in BIAS_LABEL_COLS if c in true_df.columns and c in pred_cls_df.columns]
    available_int = [c for c in BIAS_INTENSITY_COLS if c in true_df.columns and c in pred_int_df.columns]

    logger.info("Evaluating classification columns: %s", available_cls)
    logger.info("Evaluating intensity columns: %s", available_int)

    if not available_cls and not available_int:
        logger.error("No assessable bias columns found. Nothing to evaluate.")
        sys.exit(1)

    # Run evaluation
    report = full_evaluation_report(
        y_true_df=true_df,
        y_pred_cls_df=pred_cls_df,
        y_pred_int_df=pred_int_df,
        data_source=args.data_source,
    )

    print_evaluation_report(report)

    # Save outputs
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def _jsonify(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Cannot serialize {type(obj)}")

    report_path = args.output_dir / f"eval_report_{args.data_source}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=_jsonify)
    logger.info("Saved JSON report to %s", report_path)

    cls_df, int_df = report_to_dataframes(report)
    cls_df.to_csv(args.output_dir / f"eval_classification_{args.data_source}.csv", index=False)
    int_df.to_csv(args.output_dir / f"eval_intensity_{args.data_source}.csv", index=False)
    logger.info("Saved CSV reports to %s", args.output_dir)


if __name__ == "__main__":
    main()
