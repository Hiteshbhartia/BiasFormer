"""Tests for the PyTorch bias heads and masked losses.

These modules previously had no test coverage.  Includes regression tests for
three defects fixed in this revision:

1. ``BiasHead.predict()`` left the module in eval mode.
2. The ordinal intensity head initialised its cumulative thresholds in the
   wrong order (P(y>0) < P(y>3)) and was not rank-consistent.
3. ``MaskedOrdinalLoss`` applied sigmoid before BCE, giving exactly zero
   gradient for saturated, confidently wrong predictions.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from biasformer.bias_heads import (  # noqa: E402
    BiasClassificationHead,
    BiasHead,
    BiasIntensityHead,
    N_BIASES,
    N_THRESHOLDS,
)
from biasformer.bias_losses import (  # noqa: E402
    BiasLoss,
    MaskedBCEWithLogitsLoss,
    MaskedMAELoss,
    MaskedMSELoss,
    MaskedOrdinalLoss,
)

HID = 16


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


# ---------------------------------------------------------------------------
# Shapes and dtypes
# ---------------------------------------------------------------------------


class TestHeadShapes:
    def test_classification_head_shapes(self):
        head = BiasClassificationHead(HID)
        logits, probs = head(torch.randn(5, HID))
        assert logits.shape == (5, N_BIASES)
        assert probs.shape == (5, N_BIASES)
        assert torch.all((probs >= 0) & (probs <= 1))

    def test_ordinal_head_shapes_and_dtype(self):
        head = BiasIntensityHead(HID, mode="ordinal")
        logits, preds = head(torch.randn(7, HID))
        assert logits.shape == (7, N_BIASES, N_THRESHOLDS)
        assert preds.shape == (7, N_BIASES)
        assert preds.dtype == torch.long
        assert int(preds.min()) >= 0 and int(preds.max()) <= 4

    def test_regression_head_shapes(self):
        head = BiasIntensityHead(HID, mode="regression")
        logits, preds = head(torch.randn(3, HID))
        assert logits.shape == (3, N_BIASES)
        assert preds.dtype == torch.float32
        assert torch.all((preds >= 0) & (preds <= 4))

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            BiasIntensityHead(HID, mode="bogus")

    def test_combined_head_output_fields(self):
        out = BiasHead(HID)(torch.randn(2, HID))
        assert out.cls_logits.shape == (2, 4)
        assert out.int_logits.shape == (2, 4, 4)


# ---------------------------------------------------------------------------
# Rank consistency of the ordinal head (regression for defect 2)
# ---------------------------------------------------------------------------


class TestOrdinalRankConsistency:
    def test_initial_cumulative_probs_decrease(self):
        head = BiasIntensityHead(HID, mode="ordinal", dropout=0.0)
        with torch.no_grad():
            head.linear.weight.zero_()  # isolate the threshold prior
            logits, preds = head(torch.randn(1, HID))
        p = torch.sigmoid(logits)[0, 0]
        assert torch.all(p[:-1] > p[1:]), p

    def test_cumulative_probs_monotone_for_random_inputs(self):
        head = BiasIntensityHead(HID, mode="ordinal", dropout=0.0)
        # Even after scrambling the raw gap parameters, ordering must hold.
        with torch.no_grad():
            head.threshold_gaps_raw.normal_(0, 5)
            head.first_threshold.normal_(0, 5)
        logits, _ = head(torch.randn(64, HID) * 10)
        p = torch.sigmoid(logits)
        assert torch.all(p[..., :-1] >= p[..., 1:])

    def test_prediction_equals_count_of_exceeded_thresholds(self):
        head = BiasIntensityHead(HID, mode="ordinal", dropout=0.0)
        logits, preds = head(torch.randn(10, HID))
        assert torch.equal(preds, (torch.sigmoid(logits) > 0.5).sum(-1))


# ---------------------------------------------------------------------------
# predict() must not change train/eval mode (regression for defect 1)
# ---------------------------------------------------------------------------


class TestPredictMode:
    def test_predict_restores_training_mode(self):
        head = BiasHead(HID)
        head.train()
        head.predict(torch.randn(2, HID))
        assert head.training

    def test_predict_keeps_eval_mode(self):
        head = BiasHead(HID)
        head.eval()
        head.predict(torch.randn(2, HID))
        assert not head.training

    def test_predict_outputs(self):
        out = BiasHead(HID).predict(torch.randn(3, HID))
        assert set(out) == {"cls_probs", "cls_preds", "int_preds", "bias_names"}
        assert out["cls_preds"].dtype == torch.long
        assert out["bias_names"] == ["anchoring", "framing", "confirmation", "overconfidence"]


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


class TestMaskedLosses:
    def test_bce_ignores_masked_positions_even_if_nan(self):
        logits = torch.zeros(2, 4, requires_grad=True)
        targets = torch.tensor([[1.0, float("nan"), 0.0, float("nan")]] * 2)
        mask = ~torch.isnan(targets)
        loss = MaskedBCEWithLogitsLoss()(logits, targets, mask)
        assert torch.isfinite(loss)
        assert loss.item() == pytest.approx(math.log(2), rel=1e-5)
        loss.backward()
        assert torch.all(logits.grad[:, 1] == 0) and torch.all(logits.grad[:, 3] == 0)

    @pytest.mark.parametrize("cls", [MaskedBCEWithLogitsLoss, MaskedMSELoss, MaskedMAELoss])
    def test_all_masked_returns_connected_zero(self, cls):
        x = torch.randn(2, 4, requires_grad=True)
        loss = cls()(x, torch.zeros(2, 4), torch.zeros(2, 4, dtype=torch.bool))
        assert loss.item() == 0.0
        loss.backward()  # must not raise
        assert torch.all(x.grad == 0)

    def test_ordinal_all_masked_returns_connected_zero(self):
        x = torch.randn(2, 4, 4, requires_grad=True)
        loss = MaskedOrdinalLoss()(x, torch.zeros(2, 4, dtype=torch.long),
                                   torch.zeros(2, 4, dtype=torch.bool))
        loss.backward()
        assert loss.item() == 0.0

    def test_ordinal_loss_perfect_vs_wrong(self):
        target = torch.tensor([[2]])
        mask = torch.tensor([[True]])
        good = torch.tensor([[[10.0, 10.0, -10.0, -10.0]]])
        bad = torch.tensor([[[-10.0, -10.0, 10.0, 10.0]]])
        lf = MaskedOrdinalLoss()
        assert lf(good, target, mask).item() < 1e-3
        assert lf(bad, target, mask).item() > 30

    def test_ordinal_loss_gradient_not_vanishing_when_saturated(self):
        """Regression for defect 3: sigmoid→BCE gave exactly 0 gradient."""
        logits = torch.full((1, 1, 4), -200.0, requires_grad=True)
        loss = MaskedOrdinalLoss()(logits, torch.tensor([[4]]), torch.tensor([[True]]))
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.all(logits.grad < -0.5)

    def test_combined_loss_keys_and_weighting(self):
        lf = BiasLoss(classification_weight=1.0, intensity_weight=0.5)
        cls_logits = torch.zeros(2, 4)
        int_logits = torch.zeros(2, 4, 4)
        t = torch.zeros(2, 4)
        m = torch.ones(2, 4, dtype=torch.bool)
        out = lf(cls_logits, t, m, int_logits, t.long(), m)
        assert set(out) == {"cls_loss", "int_loss", "total_loss"}
        assert out["total_loss"].item() == pytest.approx(
            out["cls_loss"].item() + 0.5 * out["int_loss"].item(), rel=1e-6)

    def test_invalid_intensity_loss_type(self):
        with pytest.raises(ValueError):
            BiasLoss(intensity_loss_type="huber")

    def test_pos_weight_moves_with_module(self):
        head = BiasHead(HID, pos_weight=torch.tensor([1.0, 2.0, 3.0, 4.0]))
        assert "loss_fn.cls_loss_fn.pos_weight" in dict(head.named_buffers())
        head = head.to(torch.float64)
        assert head.loss_fn.cls_loss_fn.pos_weight.dtype == torch.float64


# ---------------------------------------------------------------------------
# Learning sanity: the head can fit a simple separable problem
# ---------------------------------------------------------------------------


class TestCanLearn:
    def test_ordinal_head_fits_toy_problem(self):
        n = 200
        x = torch.randn(n, HID)
        score = x[:, 0].contiguous()
        y = torch.bucketize(score, torch.tensor([-1.0, -0.3, 0.3, 1.0]))  # 0..4
        targets = {
            "cls_targets": (y > 0).float().unsqueeze(1).repeat(1, 4),
            "cls_mask": torch.ones(n, 4, dtype=torch.bool),
            "int_targets": y.unsqueeze(1).repeat(1, 4),
            "int_mask": torch.ones(n, 4, dtype=torch.bool),
        }
        head = BiasHead(HID, cls_dropout=0.0, int_dropout=0.0)
        opt = torch.optim.Adam(head.parameters(), lr=0.05)
        first = None
        for _ in range(150):
            opt.zero_grad()
            loss = head.compute_loss(head(x), targets)["total_loss"]
            first = first if first is not None else loss.item()
            loss.backward()
            opt.step()
        assert loss.item() < 0.5 * first
        acc = (head.predict(x)["int_preds"][:, 0] == y).float().mean().item()
        assert acc > 0.7
