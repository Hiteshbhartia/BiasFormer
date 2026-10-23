"""
biasformer.bias_losses
======================
Masked loss functions for multi-label bias classification and intensity
prediction.

The central challenge is that not all bias targets are assessable for every
trial. A trial may have:
  - A valid label (0 or 1 for classification, 0–4 for intensity)
  - A missing/NaN label (unassessable)

Missing labels MUST be excluded from loss computation; they must not be
treated as negatives (0) or contribute any gradient signal. This module
implements masked losses that handle NaN targets safely.

PyTorch dependency
------------------
This module requires PyTorch. Install with:
    pip install torch

If PyTorch is unavailable, importing this module raises an ImportError with
a clear message.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "biasformer.bias_losses requires PyTorch.\n"
        "Install it with: pip install torch\n"
        "See https://pytorch.org/get-started/locally/ for platform-specific instructions."
    ) from exc

import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Masked binary cross-entropy loss (classification)
# ---------------------------------------------------------------------------


class MaskedBCEWithLogitsLoss(nn.Module):
    """Multi-label binary cross-entropy loss with missing-label masking.

    Parameters
    ----------
    pos_weight:
        Optional 1-D tensor of shape (n_biases,) with positive-class weights
        for class-imbalance correction.  When None, all classes are weighted
        equally.
    reduction:
        'mean' (default) – mean over all valid (non-masked) elements.
        'sum'  – sum over valid elements.
        'none' – per-element loss (masked positions are 0).

    Usage
    -----
        loss_fn = MaskedBCEWithLogitsLoss()
        loss = loss_fn(logits, targets, mask)

    where:
        logits  : (batch, n_biases) – raw unnormalized scores
        targets : (batch, n_biases) – 0/1 float labels (NaN handled via mask)
        mask    : (batch, n_biases) bool – True where label is valid
    """

    def __init__(
        self,
        pos_weight: "torch.Tensor | None" = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"reduction must be 'mean', 'sum', or 'none'; got {reduction!r}")
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(
        self,
        logits: "torch.Tensor",
        targets: "torch.Tensor",
        mask: "torch.Tensor",
    ) -> "torch.Tensor":
        """
        Parameters
        ----------
        logits  : (batch, n_biases) float tensor
        targets : (batch, n_biases) float tensor – may contain NaN in masked positions
        mask    : (batch, n_biases) bool tensor – True = valid label
        """
        # Replace NaN targets with 0.0 so element-wise BCE doesn't produce NaN.
        # Masked positions will be zeroed out below, so the substituted value
        # does not affect the gradient.
        safe_targets = torch.where(mask, targets, torch.zeros_like(targets))

        # Element-wise BCE with logits
        element_loss = F.binary_cross_entropy_with_logits(
            logits,
            safe_targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )

        # Zero out masked (invalid) positions
        element_loss = element_loss * mask.float()

        if self.reduction == "none":
            return element_loss

        n_valid = mask.float().sum()
        if n_valid == 0:
            # No valid labels in this batch; return zero loss with zero gradient
            logger.warning("MaskedBCEWithLogitsLoss: batch has no valid labels.")
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        total = element_loss.sum()
        if self.reduction == "mean":
            return total / n_valid
        return total  # 'sum'


# ---------------------------------------------------------------------------
# Masked regression loss (intensity — continuous baseline)
# ---------------------------------------------------------------------------


class MaskedMSELoss(nn.Module):
    """Mean squared error loss with missing-target masking.

    Parameters
    ----------
    reduction: 'mean' | 'sum' | 'none'
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"reduction must be 'mean', 'sum', or 'none'; got {reduction!r}")
        self.reduction = reduction

    def forward(
        self,
        predictions: "torch.Tensor",
        targets: "torch.Tensor",
        mask: "torch.Tensor",
    ) -> "torch.Tensor":
        safe_targets = torch.where(mask, targets, torch.zeros_like(targets))
        element_loss = F.mse_loss(predictions, safe_targets, reduction="none")
        element_loss = element_loss * mask.float()

        if self.reduction == "none":
            return element_loss

        n_valid = mask.float().sum()
        if n_valid == 0:
            logger.warning("MaskedMSELoss: batch has no valid targets.")
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        total = element_loss.sum()
        if self.reduction == "mean":
            return total / n_valid
        return total


class MaskedMAELoss(nn.Module):
    """Mean absolute error loss with missing-target masking."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"reduction must be 'mean', 'sum', or 'none'; got {reduction!r}")
        self.reduction = reduction

    def forward(
        self,
        predictions: "torch.Tensor",
        targets: "torch.Tensor",
        mask: "torch.Tensor",
    ) -> "torch.Tensor":
        safe_targets = torch.where(mask, targets, torch.zeros_like(targets))
        element_loss = F.l1_loss(predictions, safe_targets, reduction="none")
        element_loss = element_loss * mask.float()

        if self.reduction == "none":
            return element_loss

        n_valid = mask.float().sum()
        if n_valid == 0:
            logger.warning("MaskedMAELoss: batch has no valid targets.")
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        total = element_loss.sum()
        if self.reduction == "mean":
            return total / n_valid
        return total


# ---------------------------------------------------------------------------
# Ordinal loss for intensity (Corn / cumulative ordinal loss)
# ---------------------------------------------------------------------------


class MaskedOrdinalLoss(nn.Module):
    """Ordinal cross-entropy loss using the CORN (cumulative ordinal) formulation.

    The ordinal head outputs K−1 logits (where K = 5 for 0–4 intensity
    levels). Each logit represents the log-odds of the target being in the
    k-th or higher class. The cumulative probability is:

        P(y ≥ k) = sigmoid(logit_k)

    The probability of a specific class is:
        P(y = k) = P(y ≥ k) − P(y ≥ k+1)   for k < K
        P(y = K−1) = P(y ≥ K−1)

    This formulation enforces ordinal ordering of predicted probabilities.

    Parameters
    ----------
    n_classes:
        Number of ordinal levels (default 5 for 0–4 intensity scale).
    reduction: 'mean' | 'sum'

    References
    ----------
    Shah, A.K. et al. (2021). CORN: Conditional Ordinal Regression with
    Neural Networks. NeurIPS 2021.
    """

    def __init__(self, n_classes: int = 5, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "sum"}:
            raise ValueError(f"reduction must be 'mean' or 'sum'; got {reduction!r}")
        self.n_classes = n_classes
        self.n_thresholds = n_classes - 1
        self.reduction = reduction

    def forward(
        self,
        logits: "torch.Tensor",
        targets: "torch.Tensor",
        mask: "torch.Tensor",
    ) -> "torch.Tensor":
        """
        Parameters
        ----------
        logits  : (batch, n_biases, n_thresholds) float tensor
                  Cumulative logits per bias per threshold.
        targets : (batch, n_biases) long tensor with ordinal labels 0..K−1
                  (may contain -1 or garbage in masked positions)
        mask    : (batch, n_biases) bool tensor – True = valid target
        """
        batch, n_biases, n_thresholds = logits.shape
        assert n_thresholds == self.n_thresholds, (
            f"Expected {self.n_thresholds} threshold logits, got {n_thresholds}"
        )

        # Cumulative probabilities P(y >= k) = sigmoid(logit_k)
        cum_probs = torch.sigmoid(logits)  # (batch, n_biases, n_thresholds)

        # Build ordinal one-hot encoding from integer targets
        # targets_clipped: safe for indexing even in masked positions
        targets_clipped = targets.clamp(0, self.n_classes - 1).long()

        # P(y >= k) should be 1 for k <= target, 0 for k > target
        # Build ground-truth cumulative probability vector:
        #   gt_cum[b, bias, k] = 1 if targets[b, bias] > k else 0
        k_range = torch.arange(self.n_thresholds, device=logits.device)  # (n_thresholds,)
        # Expand targets for comparison: (batch, n_biases, 1)
        targets_exp = targets_clipped.unsqueeze(-1)
        # gt_cum: 1 where target > k → i.e. target is strictly above threshold k
        gt_cum = (targets_exp > k_range).float()  # (batch, n_biases, n_thresholds)

        # Binary cross-entropy per threshold per bias per sample
        element_loss = F.binary_cross_entropy(
            cum_probs, gt_cum, reduction="none"
        )  # (batch, n_biases, n_thresholds)

        # Sum across thresholds to get per-(sample, bias) ordinal loss
        per_bias_loss = element_loss.sum(dim=-1)  # (batch, n_biases)

        # Apply mask
        per_bias_loss = per_bias_loss * mask.float()

        n_valid = mask.float().sum()
        if n_valid == 0:
            logger.warning("MaskedOrdinalLoss: batch has no valid targets.")
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        total = per_bias_loss.sum()
        if self.reduction == "mean":
            return total / n_valid
        return total


# ---------------------------------------------------------------------------
# Combined loss
# ---------------------------------------------------------------------------


class BiasLoss(nn.Module):
    """Combined classification + intensity loss for the bias prediction heads.

    Parameters
    ----------
    classification_weight:
        Weight for the classification (BCEWithLogits) loss term.
    intensity_weight:
        Weight for the intensity loss term.
    intensity_loss_type:
        'ordinal' (MaskedOrdinalLoss), 'mse', or 'mae'.
    n_intensity_classes:
        Number of ordinal classes (used only when intensity_loss_type='ordinal').
    pos_weight:
        Optional class weight tensor for classification imbalance.
    """

    def __init__(
        self,
        classification_weight: float = 1.0,
        intensity_weight: float = 0.5,
        intensity_loss_type: str = "ordinal",
        n_intensity_classes: int = 5,
        pos_weight: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__()
        self.cls_weight = classification_weight
        self.int_weight = intensity_weight
        self.cls_loss_fn = MaskedBCEWithLogitsLoss(pos_weight=pos_weight)

        if intensity_loss_type == "ordinal":
            self.int_loss_fn: nn.Module = MaskedOrdinalLoss(n_classes=n_intensity_classes)
        elif intensity_loss_type == "mse":
            self.int_loss_fn = MaskedMSELoss()
        elif intensity_loss_type == "mae":
            self.int_loss_fn = MaskedMAELoss()
        else:
            raise ValueError(
                f"intensity_loss_type must be 'ordinal', 'mse', or 'mae'; "
                f"got {intensity_loss_type!r}"
            )

        self.intensity_loss_type = intensity_loss_type

    def forward(
        self,
        cls_logits: "torch.Tensor",
        cls_targets: "torch.Tensor",
        cls_mask: "torch.Tensor",
        int_logits: "torch.Tensor",
        int_targets: "torch.Tensor",
        int_mask: "torch.Tensor",
    ) -> dict[str, "torch.Tensor"]:
        """
        Parameters
        ----------
        cls_logits   : (batch, n_biases)
        cls_targets  : (batch, n_biases) float 0/1 (NaN in masked positions)
        cls_mask     : (batch, n_biases) bool
        int_logits   : (batch, n_biases, n_thresholds) if ordinal
                       (batch, n_biases) if regression
        int_targets  : (batch, n_biases) long (ordinal) or float (regression)
        int_mask     : (batch, n_biases) bool

        Returns
        -------
        dict:
            'cls_loss'   : scalar tensor
            'int_loss'   : scalar tensor
            'total_loss' : scalar tensor (weighted sum)
        """
        cls_loss = self.cls_loss_fn(cls_logits, cls_targets, cls_mask)
        int_loss = self.int_loss_fn(int_logits, int_targets, int_mask)
        total_loss = self.cls_weight * cls_loss + self.int_weight * int_loss
        return {
            "cls_loss": cls_loss,
            "int_loss": int_loss,
            "total_loss": total_loss,
        }
