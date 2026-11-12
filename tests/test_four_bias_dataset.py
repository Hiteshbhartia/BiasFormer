"""End-to-end scope, source preservation and masked four-output contracts."""
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biasformer.bias_schema import BIAS_NAMES, LABEL_COLUMNS, INTENSITY_COLUMNS
from build_four_bias_dataset import build_tables, validate_observations


def source_tables():
    participants = pd.DataFrame([dict(experiment="grammar/exp1", participant="p1", split="train",
        bias_overconfidence=1., bias_overconfidence_intensity=2., overconfidence_gap_raw=.1,
        bias_label_reason="official key")])
    observations = pd.DataFrame([dict(experiment_id="feedback/exp1", participant_id="p2", decision_id="feedback",
        bias="confirmation", label=0., intensity=0., assessable=True, reason="learning detected",
        evidence="alpha_con=.1;alpha_dis=.3;kappa=.4", condition="complete feedback",
        method="MAP fit", level="individual", split="test"),
        dict(experiment_id="estimates/exp1", participant_id="p3", decision_id="judgments",
        bias="anchoring", label=np.nan, intensity=np.nan, assessable=False, reason="unreliable individually",
        evidence="lag1 association", condition="randomised order", method="bootstrap", level="population_only", split="val"),
        dict(experiment_id="frames/exp1", participant_id="*", decision_id="audit",
        bias="framing", label=np.nan, intensity=np.nan, assessable=False, reason="no equivalent frames",
        evidence="audit", condition="unsupported", method="audit", level="unsupported", split=None)])
    return participants, observations


def test_assembly_preserves_sources_splits_and_missing_labels():
    participants, observations = source_tables()
    original = observations.copy(deep=True)
    wide, long = build_tables(participants, observations)
    assert len(wide) == 3 and len(long) == 4
    assert {c for c in wide if c.startswith("bias_")} == set(LABEL_COLUMNS + INTENSITY_COLUMNS)
    assert wide.set_index("participant").split.to_dict() == {"p1": "train", "p2": "test", "p3": "val"}
    assert wide.bias_anchoring.isna().all() and wide.bias_framing.isna().all()
    assert wide.set_index("participant").loc["p2", "bias_confirmation"] == 0
    assert "alpha_con=.1" in wide.set_index("participant").loc["p2", "evidence_confirmation"]
    assert not any(c.startswith("answer_") for c in wide)
    pd.testing.assert_frame_equal(observations, original)


def test_invalid_scope_split_and_mask_rejected():
    p, obs = source_tables()
    bad = obs.copy(); bad.loc[0, "bias"] = "unregistered"
    with pytest.raises(ValueError, match="out-of-scope"):
        build_tables(p, bad)
    bad = obs.copy(); bad.loc[1, "label"] = 0
    with pytest.raises(ValueError, match="NaN"):
        build_tables(p, bad)
    _, long = build_tables(p, obs)
    dupe = long.iloc[[0]].copy(); dupe["split"] = "train"; dupe["decision_id"] = "different"
    with pytest.raises(ValueError, match="leakage"):
        validate_observations(pd.concat([long, dupe]))


def test_active_report_counts_and_entry_points():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "reports/person4/four_bias_dataset_analysis.json").read_text(encoding="utf-8"))
    assert tuple(report["bias_names"]) == BIAS_NAMES
    assert report["label_counts"]["confirmation"]["assessable"] == 462
    assert report["label_counts"]["anchoring"]["assessable"] == 0
    assert report["label_counts"]["framing"]["assessable"] == 0
    for name in ("build_real_bias_dataset", "build_three_bias_dataset", "build_four_bias_dataset",
                 "build_expanded_bias_dataset", "train_real_bias", "train_three_bias"):
        assert callable(importlib.import_module(name).main)


def test_all_heads_reject_extra_subset_and_reordered_outputs():
    torch = pytest.importorskip("torch")
    from biasformer.bias_heads import BiasHead, BiasClassificationHead, BiasIntensityHead
    from biasformer.training import bias_specific_targets
    for size in (1, 3, 6):
        for cls in (BiasHead, BiasClassificationHead, BiasIntensityHead):
            with pytest.raises(ValueError):
                cls(8, n_biases=size)
    with pytest.raises(ValueError):
        BiasHead(8, bias_names=list(reversed(BIAS_NAMES)))
    out = BiasHead(8)(torch.randn(2, 8))
    assert out.cls_logits.shape == (2, 4) and out.int_logits.shape == (2, 4, 4)
    assert out.int_preds.shape == (2, 4)
    yc, yi = bias_specific_targets([1, np.nan], [3, np.nan], "confirmation")
    assert yc.shape == yi.shape == (2, 4)
    assert np.isnan(yc[:, [0, 1, 3]]).all() and yc[0, 2] == 1


def test_saved_real_checkpoint_has_four_outputs_and_honest_training_metadata():
    torch = pytest.importorskip("torch")
    from biasformer.training import load_checkpoint
    from train_real_bias import targets
    root = Path(__file__).resolve().parents[1]
    artifact = root / "reports/person4/artifacts/bias_head_four_bias_seed42.pt"
    model, metadata = load_checkpoint(artifact)
    assert tuple(metadata["config"]["bias_names"]) == BIAS_NAMES
    assert tuple(metadata["head_config"]["bias_names"]) == BIAS_NAMES
    assert metadata["extra"]["trained_bias_names"] == ["overconfidence"]
    prediction = model(torch.zeros(2, metadata["in_dim"]))
    assert prediction.cls_logits.shape == prediction.int_preds.shape == (2, 4)
    participants, _ = source_tables()
    yc, yi = targets(participants, "overconfidence")
    assert np.isnan(yc[:, :3]).all() and yc[0, 3] == 1 and yi[0, 3] == 2
    # The historical artifact stays valid evidence of its original run; it is
    # never silently converted into an active four-output model.
    with pytest.raises(ValueError, match="Bias order"):
        load_checkpoint(root / "reports/person4/artifacts/bias_head_overconfidence_seed42.pt")
