"""Tests for biasformer.training and the extended metrics."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from biasformer.bias_metrics import binary_extended_metrics, ordinal_extended_metrics

torch = pytest.importorskip("torch")

from biasformer.training import (  # noqa: E402
    TrainConfig,
    fit,
    load_checkpoint,
    make_target_tensors,
    positive_class_weights,
    predict_arrays,
    save_checkpoint,
    save_history_csv,
    write_json,
)

NAN = float("nan")


def toy_data(n=120, d=10, seed=0):
    """Learnable toy problem: only bias 3 is labeled (others NaN)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    s = X[:, 0] + 0.5 * X[:, 1]
    y_cls = np.full((n, 4), NAN)
    y_int = np.full((n, 4), NAN)
    y_cls[:, 3] = (s > 0).astype(float)
    y_int[:, 3] = np.digitize(s, [-0.5, 0.0, 0.5, 1.0]).astype(float)
    return X, y_cls, y_int


class TestTargets:
    def test_nan_masked_and_filled(self):
        t = make_target_tensors(np.array([[1.0, NAN, 0.0, NAN]]), np.array([[3.0, NAN, NAN, 0.0]]))
        assert t["cls_mask"].tolist() == [[True, False, True, False]]
        assert t["int_mask"].tolist() == [[True, False, False, True]]
        assert not torch.isnan(t["cls_targets"]).any()
        assert t["int_targets"].dtype == torch.long and t["cls_targets"].dtype == torch.float32

    def test_invalid_values_rejected(self):
        with pytest.raises(ValueError):
            make_target_tensors(np.array([[0.5, NAN, NAN, NAN]]), np.full((1, 4), NAN))
        with pytest.raises(ValueError):
            make_target_tensors(np.full((1, 4), NAN), np.array([[5.0, NAN, NAN, NAN]]))
        with pytest.raises(ValueError):
            make_target_tensors(np.zeros((2, 4)), np.zeros((3, 4)))

    def test_pos_weight_ignores_nan(self):
        y = np.array([[1, NAN, NAN, 0], [0, NAN, NAN, 0], [0, NAN, NAN, 1], [0, NAN, NAN, 0]], dtype=float)
        w = positive_class_weights(y)
        assert w.tolist() == pytest.approx([3.0, 1.0, 1.0, 3.0])


class TestFit:
    def test_learns_and_is_reproducible(self):
        X, yc, yi = toy_data()
        cfg = TrainConfig(seed=7, max_epochs=15, patience=50, batch_size=32, lr=1e-2)
        m1, h1 = fit(X[:80], yc[:80], yi[:80], X[80:], yc[80:], yi[80:], cfg)
        m2, h2 = fit(X[:80], yc[:80], yi[:80], X[80:], yc[80:], yi[80:], cfg)
        assert [h["train_total_loss"] for h in h1] == pytest.approx([h["train_total_loss"] for h in h2])
        assert h1[-1]["train_total_loss"] < h1[0]["train_total_loss"]
        pred = predict_arrays(m1, torch.as_tensor(X[80:]))
        acc = ((pred["cls_probs"][:, 3] >= 0.5) == yc[80:, 3]).mean()
        assert acc > 0.75
        assert pred["int_preds"].shape == (40, 4)
        assert set(np.unique(pred["int_preds"])) <= {0, 1, 2, 3, 4}

    def test_unlabeled_biases_get_no_gradient(self):
        X, yc, yi = toy_data(n=40)
        cfg = TrainConfig(seed=0, max_epochs=1, patience=5, dropout=0.0)
        torch.manual_seed(0)
        from biasformer.bias_heads import BiasHead
        from biasformer.training import EncoderWithBiasHead, FeatureEncoder

        model = EncoderWithBiasHead(FeatureEncoder(10, 16, 0.0), BiasHead(16, cls_dropout=0.0, int_dropout=0.0))
        out = model(torch.as_tensor(X))
        loss = model.compute_loss(out, make_target_tensors(yc, yi))["total_loss"]
        loss.backward()
        g_cls = model.head.cls_head.linear.weight.grad
        assert torch.all(g_cls[:3] == 0) and torch.any(g_cls[3] != 0)
        g_int = model.head.int_head.linear.weight.grad
        assert torch.all(g_int[:3] == 0) and torch.any(g_int[3] != 0)

    def test_early_stopping_keeps_best(self):
        X, yc, yi = toy_data()
        cfg = TrainConfig(seed=1, max_epochs=40, patience=2, lr=5e-2)
        _, hist = fit(X[:80], yc[:80], yi[:80], X[80:], yc[80:], yi[80:], cfg)
        best = min(h["val_total_loss"] for h in hist)
        assert sum(h["is_best"] for h in hist) >= 1
        assert [h for h in hist if h["is_best"]][-1]["val_total_loss"] == best


class TestPersistence:
    def test_checkpoint_roundtrip(self, tmp_path):
        X, yc, yi = toy_data(n=60)
        cfg = TrainConfig(seed=3, max_epochs=3)
        model, hist = fit(X[:40], yc[:40], yi[:40], X[40:], yc[40:], yi[40:], cfg)
        save_checkpoint(model, cfg, tmp_path / "c.pt")
        save_history_csv(hist, tmp_path / "h.csv")
        loaded, ckpt = load_checkpoint(tmp_path / "c.pt")
        a = predict_arrays(model, torch.as_tensor(X))
        b = predict_arrays(loaded, torch.as_tensor(X))
        np.testing.assert_allclose(a["cls_probs"], b["cls_probs"], rtol=1e-6)
        assert ckpt["config"]["seed"] == 3
        assert (tmp_path / "h.csv").read_text().startswith("epoch,")

    def test_write_json_nan_to_null(self, tmp_path):
        write_json({"a": NAN, "b": [np.float32(1.5), np.int64(2)], "c": np.float64("nan")}, tmp_path / "x.json")
        assert json.loads((tmp_path / "x.json").read_text()) == {"a": None, "b": [1.5, 2], "c": None}


class TestExtendedMetrics:
    def test_binary(self):
        y = np.array([0, 0, 1, 1, NAN, 1])
        p = np.array([0.1, 0.6, 0.8, 0.9, 0.5, 0.7])
        m = binary_extended_metrics(y, p)
        assert m["n_valid"] == 5 and m["auroc"] == 1.0
        assert m["accuracy"] == pytest.approx(0.8)
        assert m["balanced_accuracy"] == pytest.approx(0.75)

    def test_binary_single_class_auroc_none(self):
        m = binary_extended_metrics(np.ones(6), np.linspace(0, 1, 6))
        assert m["auroc"] is None and m["balanced_accuracy"] is None

    def test_binary_insufficient(self):
        assert binary_extended_metrics(np.array([1, NAN]), np.array([1, 1]))["warning"]

    def test_ordinal(self):
        y = np.array([0, 1, 2, 3, 4, NAN])
        m = ordinal_extended_metrics(y, np.array([0, 1, 2, 3, 4, 0]))
        assert m["quadratic_weighted_kappa"] == pytest.approx(1.0) and m["exact_accuracy"] == 1.0
        m2 = ordinal_extended_metrics(y, np.array([1, 2, 3, 4, 3, 0]))
        assert m2["within_one_accuracy"] == 1.0 and m2["exact_accuracy"] == 0.0
        assert m2["mae"] == pytest.approx(1.0)
        assert math.isfinite(m2["quadratic_weighted_kappa"])
