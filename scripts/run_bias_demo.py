"""
scripts/run_bias_demo.py
========================
End-to-end demonstration of the Person 4 bias pipeline on synthetic data.

This script exercises the complete pipeline WITHOUT requiring:
  - The Psych-101 dataset (uses synthetic data)
  - PyTorch (bias heads are demoed with a stub if torch is unavailable)
  - A trained encoder (random hidden states are used)

The demo:
  1. Loads synthetic trial data
  2. Validates required fields
  3. Applies all four bias operationalizations
  4. Generates intensity targets
  5. Saves a model-ready dataset
  6. Attempts to instantiate the bias prediction heads
  7. Runs a forward pass and computes masked losses (if torch available)
  8. Runs the evaluation pipeline on synthetic ground truth
  9. Prints a full evaluation report

Usage
-----
    python scripts/run_bias_demo.py
    python scripts/run_bias_demo.py --output-dir output/bias_demo
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biasformer.bias_intensity import (
    add_intensity_columns,
    get_threshold_documentation,
)
from biasformer.bias_labels import (
    BIAS_INTENSITY_COLS,
    BIAS_LABEL_COLS,
    EXPERIMENT_CONDITION_METADATA,
    get_labeling_report,
    label_all_experiments,
)
from biasformer.bias_metrics import (
    full_evaluation_report,
    print_evaluation_report,
    report_to_dataframes,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
)
logger = logging.getLogger("run_bias_demo")

RANDOM_SEED = 42
HIDDEN_DIM = 64  # small for demo


def step1_load_and_validate(data_path: Path) -> pd.DataFrame:
    """Load and validate synthetic trial data."""
    logger.info("STEP 1: Loading synthetic trial data from %s", data_path)
    df = pd.read_csv(data_path)
    assert "SYNTHETIC_NOTE" in df.columns, "Expected SYNTHETIC_NOTE column in synthetic data"
    assert all(df["SYNTHETIC_NOTE"].str.startswith("SYNTHETIC_DEMONSTRATION")), \
        "All rows must have SYNTHETIC_DEMONSTRATION_DATA_NOT_REAL note"

    required_cols = ["experiment", "participant", "trial_index", "current_decision", "outcome"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info("  Loaded %d trials across %d experiments, %d participants",
                len(df), df["experiment"].nunique(), df["participant"].nunique())
    print(f"  Experiments: {df['experiment'].unique().tolist()}")
    return df


def step2_apply_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all four bias operationalizations."""
    logger.info("STEP 2: Applying bias labels...")
    labeled = label_all_experiments(df)

    # Add raw measurements for intensity.
    # build_bias_labels is reachable because the script's parent directory
    # (project root) is on sys.path; scripts/ is a namespace package from
    # the root, so both import styles work.  We use the flat form here to
    # avoid coupling to any particular package layout.
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # ensure scripts/ is on path
    from build_bias_labels import _add_raw_measurements, MEASUREMENT_COL_DEFAULTS
    labeled = _add_raw_measurements(labeled)
    labeled = add_intensity_columns(labeled, measurement_cols=MEASUREMENT_COL_DEFAULTS)

    report = get_labeling_report(labeled)
    print("\n  Bias Label Report:")
    print(report.to_string(index=False))
    return labeled


def step3_check_leakage(labeled: pd.DataFrame) -> None:
    """Verify that intensity/label columns are separate from input features."""
    logger.info("STEP 3: Checking label/feature separation...")
    input_feature_cols = {
        "instruction", "state", "options", "previous_action",
        "previous_outcome", "current_decision",
    }
    label_cols_set = set(BIAS_LABEL_COLS + BIAS_INTENSITY_COLS)
    overlap = input_feature_cols & label_cols_set
    assert not overlap, f"Label/feature overlap detected: {overlap}"
    logger.info("  OK: no label columns overlap with input feature columns.")


def step4_participant_split(labeled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Participant-held-out split (mirrors Person 1's methodology)."""
    logger.info("STEP 4: Creating participant-held-out split...")
    rng = np.random.default_rng(RANDOM_SEED)

    trains, vals, tests = [], [], []
    for exp, group in labeled.groupby("experiment"):
        participants = group["participant"].unique()
        rng.shuffle(participants)
        n = len(participants)
        n_train = max(1, int(n * 0.7))
        n_val = max(1, int(n * 0.15))

        train_ids = set(participants[:n_train])
        val_ids = set(participants[n_train : n_train + n_val])
        test_ids = set(participants[n_train + n_val :])

        trains.append(group[group["participant"].isin(train_ids)])
        vals.append(group[group["participant"].isin(val_ids)])
        tests.append(group[group["participant"].isin(test_ids)])

    train_df = pd.concat(trains, ignore_index=True)
    val_df = pd.concat(vals, ignore_index=True)
    test_df = pd.concat(tests, ignore_index=True)

    # Leakage check: no participant appears in >1 split
    train_pids = set(train_df["participant"].unique())
    val_pids = set(val_df["participant"].unique())
    test_pids = set(test_df["participant"].unique())
    assert not (train_pids & val_pids), "Train/val participant overlap!"
    assert not (train_pids & test_pids), "Train/test participant overlap!"
    assert not (val_pids & test_pids), "Val/test participant overlap!"
    logger.info("  Split: train=%d, val=%d, test=%d trials", len(train_df), len(val_df), len(test_df))
    logger.info("  Leakage check passed: no participant in >1 split.")
    return train_df, val_df, test_df


def step5_save_model_ready(labeled: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    """Save model-ready dataset with all bias columns."""
    logger.info("STEP 5: Saving model-ready dataset...")
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    # Full labeled dataset
    parquet_path = output_dir / "bias_labeled_synthetic.parquet"
    labeled.to_parquet(parquet_path, index=False)
    paths["parquet"] = parquet_path

    # CSV (drop list columns)
    list_cols = [c for c in labeled.columns if labeled[c].apply(lambda x: isinstance(x, list)).any()]
    csv_path = output_dir / "bias_labeled_synthetic.csv"
    labeled.drop(columns=list_cols, errors="ignore").to_csv(csv_path, index=False)
    paths["csv"] = csv_path

    # Threshold documentation
    thresh_df = get_threshold_documentation()
    thresh_path = output_dir / "intensity_thresholds.csv"
    thresh_df.to_csv(thresh_path, index=False)
    paths["thresholds"] = thresh_path

    logger.info("  Saved to %s", output_dir)
    return paths


def step6_instantiate_heads() -> bool:
    """Attempt to instantiate bias heads (requires torch)."""
    logger.info("STEP 6: Instantiating bias prediction heads...")
    try:
        import torch
        from biasformer.bias_heads import BiasHead
        head = BiasHead(hidden_dim=HIDDEN_DIM)
        logger.info("  BiasHead instantiated: %s", head)
        return True
    except ImportError:
        logger.warning(
            "  PyTorch not available. Bias heads cannot be instantiated.\n"
            "  Install with: pip install torch\n"
            "  The heads module (biasformer/bias_heads.py) is ready to use once torch is installed."
        )
        return False


def step7_forward_pass_and_loss(labeled: pd.DataFrame) -> dict | None:
    """Run a forward pass + compute masked losses with random hidden states."""
    logger.info("STEP 7: Forward pass and loss computation...")
    try:
        import torch
        from biasformer.bias_heads import BiasHead
        from biasformer.bias_losses import BiasLoss

        rng = torch.Generator()
        rng.manual_seed(RANDOM_SEED)

        n_rows = min(16, len(labeled))
        batch_size = n_rows

        # Simulate encoder output (random hidden states)
        hidden = torch.randn(batch_size, HIDDEN_DIM, generator=rng)

        # Seed the global RNG too: BiasHead weight initialisation uses it,
        # and without this the reported demo losses change on every run.
        torch.manual_seed(RANDOM_SEED)
        head = BiasHead(hidden_dim=HIDDEN_DIM, intensity_mode="ordinal")
        head.eval()

        with torch.no_grad():
            outputs = head(hidden)

        logger.info("  cls_logits shape: %s", tuple(outputs.cls_logits.shape))
        logger.info("  int_logits shape: %s", tuple(outputs.int_logits.shape))
        logger.info("  int_preds shape:  %s", tuple(outputs.int_preds.shape))

        # Build targets from labeled data
        subset = labeled.iloc[:n_rows]

        cls_targets_np = subset[BIAS_LABEL_COLS].to_numpy(dtype=float)
        cls_mask_np = ~np.isnan(cls_targets_np)
        cls_targets_np[~cls_mask_np] = 0.0  # fill NaN for tensor creation

        int_targets_np = subset[BIAS_INTENSITY_COLS].to_numpy(dtype=float)
        int_mask_np = ~np.isnan(int_targets_np)
        int_targets_np[~int_mask_np] = 0.0

        cls_targets = torch.tensor(cls_targets_np, dtype=torch.float32)
        cls_mask = torch.tensor(cls_mask_np, dtype=torch.bool)
        int_targets = torch.tensor(int_targets_np, dtype=torch.long)
        int_mask = torch.tensor(int_mask_np, dtype=torch.bool)

        targets = {
            "cls_targets": cls_targets,
            "cls_mask":    cls_mask,
            "int_targets": int_targets,
            "int_mask":    int_mask,
        }

        head.train()
        outputs_train = head(hidden)
        losses = head.compute_loss(outputs_train, targets)

        result = {
            "cls_loss":   float(losses["cls_loss"].item()),
            "int_loss":   float(losses["int_loss"].item()),
            "total_loss": float(losses["total_loss"].item()),
            "n_valid_cls_labels": int(cls_mask.sum().item()),
            "n_valid_int_labels": int(int_mask.sum().item()),
        }
        logger.info("  Losses: %s", result)

        # Inference predictions
        preds = head.predict(hidden)
        result["cls_probs_sample"] = preds["cls_probs"][0].tolist()
        result["int_preds_sample"] = preds["int_preds"][0].tolist()

        return result

    except ImportError:
        logger.warning("  PyTorch not available; skipping forward pass.")
        return None


def step8_evaluate(labeled: pd.DataFrame, output_dir: Path) -> dict:
    """Run evaluation metrics on synthetic labeled data with mock predictions."""
    logger.info("STEP 8: Running evaluation metrics...")

    # Build mock predictions (placeholder — use actual model preds in practice)
    # For demo: predict majority class (1 for assessable, NaN propagated)
    rng = np.random.default_rng(RANDOM_SEED)

    pred_cls = pd.DataFrame(index=labeled.index)
    pred_int = pd.DataFrame(index=labeled.index)

    for col in BIAS_LABEL_COLS:
        # Simulate a somewhat accurate predictor: 80% accuracy on valid labels
        true_vals = labeled[col].to_numpy(dtype=float)
        preds = np.where(
            ~np.isnan(true_vals),
            np.where(rng.random(len(true_vals)) < 0.8, true_vals, 1 - true_vals),
            np.nan,
        )
        pred_cls[col] = preds

    for col in BIAS_INTENSITY_COLS:
        true_vals = labeled[col].to_numpy(dtype=float)
        noise = rng.integers(-1, 2, size=len(true_vals))
        preds = np.where(
            ~np.isnan(true_vals),
            np.clip(true_vals + noise, 0, 4),
            np.nan,
        )
        pred_int[col] = preds

    report = full_evaluation_report(
        y_true_df=labeled,
        y_pred_cls_df=pred_cls,
        y_pred_int_df=pred_int,
        data_source="synthetic",
    )
    report["prediction_source"] = (
        "SIMULATED predictor, NOT a trained model: each valid binary label is "
        "flipped with probability 0.2 and each valid intensity gets uniform "
        "integer noise in {-1,0,+1} (seed 42). These metrics only exercise the "
        "metric code."
    )

    print_evaluation_report(report)

    # Save metrics to JSON and CSV
    with open(output_dir / "eval_report_synthetic.json", "w") as f:
        # Convert numpy types for JSON serialization
        def _jsonify(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            raise TypeError(f"Cannot serialize {type(obj)}")
        json.dump(report, f, indent=2, default=_jsonify)
    logger.info("  Saved JSON report to %s", output_dir / "eval_report_synthetic.json")

    cls_df, int_df = report_to_dataframes(report)
    cls_df.to_csv(output_dir / "eval_classification_synthetic.csv", index=False)
    int_df.to_csv(output_dir / "eval_intensity_synthetic.csv", index=False)
    logger.info("  Saved CSV reports to %s", output_dir)

    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the BiasFormer Person 4 demo pipeline.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output") / "bias_demo",
        help="Directory for demo outputs.",
    )
    args = parser.parse_args(argv)

    print("\n" + "=" * 70)
    print("BiasFormer Person 4 — End-to-End Demo Pipeline")
    print("=" * 70)
    print("ALL DATA USED IN THIS DEMO IS SYNTHETIC.")
    print("Results do not represent real human cognitive bias measurements.\n")

    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample" / "synthetic_trials.csv"

    df = step1_load_and_validate(sample_path)
    labeled = step2_apply_labels(df)
    step3_check_leakage(labeled)
    train_df, val_df, test_df = step4_participant_split(labeled)
    paths = step5_save_model_ready(labeled, args.output_dir)
    torch_available = step6_instantiate_heads()
    forward_result = step7_forward_pass_and_loss(labeled)
    eval_report = step8_evaluate(labeled, args.output_dir)

    summary = {
        "data_source": "synthetic",
        "note": "ALL DATA IS SYNTHETIC (data/sample/synthetic_trials.csv). Nothing here is evidence about real human behaviour.",
        "n_trials": int(len(labeled)),
        "n_participants": int(labeled["participant"].nunique()),
        "label_report": get_labeling_report(labeled).to_dict(orient="records"),
        "split_sizes": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "torch_available": bool(torch_available),
        "untrained_head_forward_pass_on_random_hidden_states": forward_result,
        "evaluation_with_simulated_predictions": eval_report,
    }
    def _clean(o):  # strict JSON: NaN/inf -> null, numpy scalars -> Python
        if hasattr(o, "item") and not isinstance(o, (list, dict)):
            o = o.item()
        if isinstance(o, float):
            return o if np.isfinite(o) else None
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        return o

    (args.output_dir / "demo_summary.json").write_text(
        json.dumps(_clean(summary), indent=2, allow_nan=False), encoding="utf-8")

    print("\n" + "=" * 70)
    print("Demo Complete!")
    print(f"  Output directory:    {args.output_dir.resolve()}")
    print(f"  PyTorch available:   {torch_available}")
    if forward_result:
        print(f"  Forward pass losses: {forward_result}")
    print("\nNext steps for integration:")
    print("  - Connect Person 2's ModernBERT encoder: pass pooled hidden states to BiasHead")
    print("  - Connect Person 3's RL feedback: use bias labels as auxiliary supervision")
    print("  - Run on real Psych-101 data with condition metadata for actual bias assessment")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
