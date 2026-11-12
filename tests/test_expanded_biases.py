"""Four-output contract tests (legacy filename retained for compatibility)."""
import numpy as np
import pytest
from biasformer.bias_schema import BIAS_NAMES

torch = pytest.importorskip("torch")
NAN = float("nan")

class TestConfigurableHeads:
    def test_four_bias_head_shapes(self):
        from biasformer.bias_heads import BiasHead
        head = BiasHead(hidden_dim=8, bias_names=list(BIAS_NAMES))
        out = head(torch.randn(3, 8))
        assert out.cls_logits.shape == (3, 4) and out.int_logits.shape == (3, 4, 4)
        assert head.predict(torch.randn(2, 8))["bias_names"] == list(BIAS_NAMES)
        assert head.config()["bias_names"] == list(BIAS_NAMES)

    def test_invalid_configs(self):
        from biasformer.bias_heads import BiasHead
        with pytest.raises(ValueError):
            BiasHead(8, n_biases=3, bias_names=["a", "b"])
        with pytest.raises(ValueError):
            BiasHead(8, bias_names=["a", "a"])
        with pytest.raises(ValueError):
            BiasHead(8, bias_names=["a", "b"], pos_weight=torch.ones(3))

    def test_default_is_original_four(self):
        from biasformer.bias_heads import BiasHead
        assert BiasHead(8).bias_names == ["anchoring", "framing", "confirmation", "overconfidence"]
        with pytest.raises(ValueError):
            BiasHead(8, n_biases=1)

    def test_partially_labeled_four_bias_training_and_checkpoint(self, tmp_path):
        from biasformer.training import TrainConfig, fit, load_checkpoint, predict_arrays, save_checkpoint
        rng = np.random.default_rng(0)
        n, d = 90, 6
        X = rng.normal(size=(n, d)).astype(np.float32)
        yc = np.full((n, 4), NAN)
        yi = np.full((n, 4), NAN)
        yc[:45, 2] = (X[:45, 0] > 0).astype(float)
        yi[:45, 2] = np.where(X[:45, 0] > 0, 2.0, 0.0)
        yc[45:, 3] = (X[45:, 1] > 0).astype(float)
        yi[45:, 3] = np.where(X[45:, 1] > 0, 3.0, 0.0)
        cfg = TrainConfig(seed=0, max_epochs=5, bias_names=list(BIAS_NAMES))
        idx = rng.permutation(n)
        tr, va = idx[:70], idx[70:]
        model, hist = fit(X[tr], yc[tr], yi[tr], X[va], yc[va], yi[va], cfg)
        assert all(np.isfinite(h["train_total_loss"]) for h in hist)
        save_checkpoint(model, cfg, tmp_path / "m.pt")
        loaded, ckpt = load_checkpoint(tmp_path / "m.pt")
        assert loaded.head.bias_names == list(BIAS_NAMES)
        np.testing.assert_allclose(predict_arrays(model, torch.as_tensor(X))["cls_probs"],
                                   predict_arrays(loaded, torch.as_tensor(X))["cls_probs"], rtol=1e-6)

    def test_bias_names_must_match_label_columns(self):
        from biasformer.training import TrainConfig, fit
        X = np.zeros((10, 3), dtype=np.float32)
        y = np.full((10, 2), NAN)
        with pytest.raises(ValueError):
            fit(X, y, y, X, y, y, TrainConfig(max_epochs=1, bias_names=["a", "b", "c"]))
