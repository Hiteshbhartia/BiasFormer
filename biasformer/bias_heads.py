"""
biasformer.bias_heads
=====================
PyTorch prediction heads for cognitive-bias classification and intensity
estimation.

Architecture
------------
Both heads accept a pooled encoder representation (e.g., the [CLS] token
from ModernBERT or an averaged sequence representation).

BiasClassificationHead:
    Linear(hidden_dim → n_biases)   →  sigmoid(logits) → multi-label probs
    Loss: BCEWithLogitsLoss (masked)

BiasIntensityHead:
    Linear(hidden_dim → n_biases * n_thresholds)  →  reshaped ordinal logits
    OR
    Linear(hidden_dim → n_biases)  →  regression scores
    Loss: MaskedOrdinalLoss (default) or MaskedMSELoss/MaskedMAELoss

BiasHead (combined):
    Shares the same hidden representation; produces classification and
    intensity outputs in a single forward pass.  The set and order of bias
    outputs is configurable via ``bias_names`` (K outputs).

Shapes (B = batch, H = hidden_dim, K = len(bias_names), C = 5 levels)
------------------------------------------------------------------
    input  hidden      (B, H)        float, pooled encoder output
    cls_logits/probs   (B, K)        float; probs = sigmoid(logits)
    int_logits         (B, K, C−1)   float, ordinal: logit_k = log-odds P(y > k)
                       (B, K)        float, regression mode
    int_preds          (B, K)        long 0..C−1 (ordinal) / float (regression)
    targets            cls_targets (B, K) float 0/1, cls_mask (B, K) bool,
                       int_targets (B, K) long 0..4, int_mask (B, K) bool

Integration with Person 2 (ModernBERT encoder)
----------------------------------------------
Connect via the shared encoder representation:

    from biasformer.bias_heads import BiasHead

    # encoder: any model that returns (batch, seq_len, hidden_dim) or
    #           (batch, hidden_dim) for pooled
    bias_head = BiasHead(hidden_dim=encoder.config.hidden_size)

    # During training:
    hidden = encoder(input_ids, attention_mask)  # (batch, hidden_dim)
    outputs = bias_head(hidden)
    losses = bias_head.compute_loss(outputs, targets)

PyTorch dependency
------------------
    pip install torch

See https://pytorch.org/get-started/locally/ for platform-specific wheels.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "biasformer.bias_heads requires PyTorch.\n"
        "Install it with: pip install torch"
    ) from exc

import logging
from typing import NamedTuple

from biasformer.bias_losses import (
    BiasLoss,
    MaskedBCEWithLogitsLoss,
    MaskedMAELoss,
    MaskedMSELoss,
    MaskedOrdinalLoss,
)

logger = logging.getLogger(__name__)

N_BIASES = 4          # anchoring, framing, confirmation, overconfidence
N_INTENSITY_CLASSES = 5   # 0–4 ordinal scale
N_THRESHOLDS = N_INTENSITY_CLASSES - 1  # 4 cumulative thresholds

BIAS_NAMES = ["anchoring", "framing", "confirmation", "overconfidence"]


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------


class BiasHeadOutput(NamedTuple):
    """Structured output from BiasHead.forward().

    Fields
    ------
    cls_logits   : (batch, n_biases) – raw classification logits
    cls_probs    : (batch, n_biases) – sigmoid probabilities
    int_logits   : (batch, n_biases, n_thresholds) or (batch, n_biases)
                   depending on intensity_mode
    int_preds    : (batch, n_biases) – ordinal class predictions (long)
                   or regression scores (float)
    """
    cls_logits: "torch.Tensor"
    cls_probs:  "torch.Tensor"
    int_logits: "torch.Tensor"
    int_preds:  "torch.Tensor"


# ---------------------------------------------------------------------------
# Classification head
# ---------------------------------------------------------------------------


class BiasClassificationHead(nn.Module):
    """Multi-label binary classifier for the four cognitive biases.

    Parameters
    ----------
    hidden_dim:
        Dimensionality of the encoder's pooled representation.
    n_biases:
        Number of bias labels (default 4).
    dropout:
        Dropout rate applied to the input representation before the linear
        layer.  Set to 0.0 to disable.

    Forward input
    -------------
    hidden : (batch, hidden_dim) – pooled encoder representation

    Forward output
    --------------
    logits : (batch, n_biases)
    probs  : (batch, n_biases)
    """

    def __init__(
        self,
        hidden_dim: int,
        n_biases: int = N_BIASES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.linear = nn.Linear(hidden_dim, n_biases)
        self.n_biases = n_biases
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, hidden: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        """
        Returns
        -------
        logits : (batch, n_biases)
        probs  : (batch, n_biases) – sigmoid(logits)
        """
        x = self.dropout(hidden)
        logits = self.linear(x)
        probs = torch.sigmoid(logits)
        return logits, probs


# ---------------------------------------------------------------------------
# Intensity head
# ---------------------------------------------------------------------------


class BiasIntensityHead(nn.Module):
    """Per-bias intensity prediction head.

    Supports two modes:

    'ordinal' (default):
        Outputs (batch, n_biases, n_thresholds) cumulative logits for use
        with MaskedOrdinalLoss, where logit_k models log-odds P(y > k).
        The head is RANK-CONSISTENT (CORAL-style, Cao et al. 2020): each bias
        has ONE latent score s = w·h, and K−1 thresholds that are
        constrained to be strictly decreasing:
            logit_k = s + b_k,   b_0 > b_1 > ... > b_{K-2}
        so P(y>0) ≥ P(y>1) ≥ ... always holds and the predicted class
            pred = (sigmoid(logits) > 0.5).sum(dim=-1)
        is a well-defined ordinal level.

    'regression':
        Outputs (batch, n_biases) continuous scores.  Predicted ordinal class
        is obtained by clamping + rounding.

    Parameters
    ----------
    hidden_dim:
        Encoder hidden dimension.
    n_biases:
        Number of bias labels (default 4).
    n_classes:
        Number of ordinal intensity levels (default 5 for 0–4).
    mode:
        'ordinal' or 'regression'.
    dropout:
        Dropout rate.
    """

    def __init__(
        self,
        hidden_dim: int,
        n_biases: int = N_BIASES,
        n_classes: int = N_INTENSITY_CLASSES,
        mode: str = "ordinal",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if mode not in {"ordinal", "regression"}:
            raise ValueError(f"mode must be 'ordinal' or 'regression'; got {mode!r}")

        self.n_biases = n_biases
        self.n_classes = n_classes
        self.n_thresholds = n_classes - 1
        self.mode = mode

        self.dropout = nn.Dropout(p=dropout)
        # One latent score per bias in both modes (no bias term in ordinal
        # mode: the per-threshold offsets play that role).
        self.linear = nn.Linear(hidden_dim, n_biases, bias=(mode == "regression"))
        if mode == "ordinal":
            # First threshold offset + positive gaps → strictly ordered offsets.
            self.first_threshold = nn.Parameter(torch.zeros(n_biases))
            self.threshold_gaps_raw = nn.Parameter(torch.zeros(n_biases, max(self.n_thresholds - 1, 0)))
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.linear.weight)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)
        if self.mode == "ordinal":
            # Initial offsets ≈ (+1.0, +0.33, −0.33, −1.0): with s≈0 this gives
            # decreasing P(y>k), i.e. a sensible "lower levels more likely" prior.
            with torch.no_grad():
                self.first_threshold.fill_(1.0)
                if self.n_thresholds > 1:
                    gap = 2.0 / (self.n_thresholds - 1)
                    # inverse softplus so that softplus(raw) == gap
                    self.threshold_gaps_raw.fill_(float(torch.log(torch.expm1(torch.tensor(gap)))))

    def threshold_offsets(self) -> "torch.Tensor":
        """Return the (n_biases, n_thresholds) strictly decreasing offsets b_k."""
        gaps = nn.functional.softplus(self.threshold_gaps_raw)
        dec = torch.cat([torch.zeros_like(self.first_threshold).unsqueeze(-1),
                         torch.cumsum(gaps, dim=-1)], dim=-1)
        return self.first_threshold.unsqueeze(-1) - dec

    def forward(self, hidden: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        """
        Returns
        -------
        logits : (batch, n_biases, n_thresholds) if ordinal
                 (batch, n_biases)                if regression
        preds  : (batch, n_biases) long (ordinal class) or float (regression)
        """
        x = self.dropout(hidden)
        raw = self.linear(x)  # (batch, n_biases)

        if self.mode == "ordinal":
            logits = raw.unsqueeze(-1) + self.threshold_offsets().unsqueeze(0)
            # Predicted class = number of thresholds exceeded (rank-consistent)
            preds = (logits > 0).sum(dim=-1).long()
        else:
            logits = raw  # (batch, n_biases)
            # Clamp regression output to valid ordinal range
            preds = torch.clamp(raw, 0, self.n_classes - 1)

        return logits, preds


# ---------------------------------------------------------------------------
# Combined bias head
# ---------------------------------------------------------------------------


class BiasHead(nn.Module):
    """Combined bias classification + intensity head.

    This is the primary interface for integration with the shared encoder.

    Parameters
    ----------
    hidden_dim:
        Encoder hidden dimension (e.g., 768 for ModernBERT-base).
    n_biases:
        Number of bias outputs.  Ignored when ``bias_names`` is given.
    bias_names:
        Ordered list of bias names, one output column each (e.g.
        ``biasformer.bias_registry.EXTENDED_BIAS_NAMES``).  Defaults to the
        original four biases.  The order defines the column order of all
        targets, masks and outputs.
    n_intensity_classes:
        Number of ordinal intensity levels (default 5 for 0–4 scale).
    intensity_mode:
        'ordinal' or 'regression'.
    cls_dropout, int_dropout:
        Dropout rates for each sub-head.
    classification_weight, intensity_weight:
        Loss weighting.
    intensity_loss_type:
        'ordinal', 'mse', or 'mae'.
    pos_weight:
        Optional class-weight tensor for classification imbalance.

    Example
    -------
        # Integration with Person 2's encoder:
        head = BiasHead(hidden_dim=768)
        head.train()

        # hidden: pooled encoder output (batch, 768)
        outputs = head(hidden)

        # Compute loss
        targets = {
            'cls_targets': cls_tensor,    # (batch, 4) float 0/1/NaN
            'cls_mask': cls_mask,         # (batch, 4) bool
            'int_targets': int_tensor,    # (batch, 4) long or float
            'int_mask': int_mask,         # (batch, 4) bool
        }
        losses = head.compute_loss(outputs, targets)
    """

    def __init__(
        self,
        hidden_dim: int,
        n_biases: int | None = None,
        n_intensity_classes: int = N_INTENSITY_CLASSES,
        intensity_mode: str = "ordinal",
        cls_dropout: float = 0.1,
        int_dropout: float = 0.1,
        classification_weight: float = 1.0,
        intensity_weight: float = 0.5,
        intensity_loss_type: str = "ordinal",
        pos_weight: "torch.Tensor | None" = None,
        bias_names: "list[str] | None" = None,
    ) -> None:
        super().__init__()
        if bias_names is None:
            n = N_BIASES if n_biases is None else int(n_biases)
            bias_names = BIAS_NAMES[:n] if n <= len(BIAS_NAMES) else [f"bias_{i}" for i in range(n)]
        elif n_biases is not None and int(n_biases) != len(bias_names):
            raise ValueError(f"n_biases={n_biases} disagrees with len(bias_names)={len(bias_names)}")
        if len(set(bias_names)) != len(bias_names) or not bias_names:
            raise ValueError(f"bias_names must be non-empty and unique; got {bias_names}")
        n_biases = len(bias_names)
        if pos_weight is not None and torch.as_tensor(pos_weight).numel() != n_biases:
            raise ValueError(f"pos_weight has {torch.as_tensor(pos_weight).numel()} entries for {n_biases} biases")
        self.n_biases = n_biases
        self.n_intensity_classes = n_intensity_classes
        self.intensity_mode = intensity_mode
        self.bias_names = list(bias_names)

        self.cls_head = BiasClassificationHead(
            hidden_dim=hidden_dim,
            n_biases=n_biases,
            dropout=cls_dropout,
        )
        self.int_head = BiasIntensityHead(
            hidden_dim=hidden_dim,
            n_biases=n_biases,
            n_classes=n_intensity_classes,
            mode=intensity_mode,
            dropout=int_dropout,
        )
        self.loss_fn = BiasLoss(
            classification_weight=classification_weight,
            intensity_weight=intensity_weight,
            intensity_loss_type=intensity_loss_type,
            n_intensity_classes=n_intensity_classes,
            pos_weight=pos_weight,
        )

    def forward(self, hidden: "torch.Tensor") -> BiasHeadOutput:
        """
        Parameters
        ----------
        hidden : (batch, hidden_dim) – pooled encoder representation

        Returns
        -------
        BiasHeadOutput namedtuple with:
            cls_logits, cls_probs, int_logits, int_preds
        """
        cls_logits, cls_probs = self.cls_head(hidden)
        int_logits, int_preds = self.int_head(hidden)
        return BiasHeadOutput(
            cls_logits=cls_logits,
            cls_probs=cls_probs,
            int_logits=int_logits,
            int_preds=int_preds,
        )

    def compute_loss(
        self,
        outputs: BiasHeadOutput,
        targets: dict[str, "torch.Tensor"],
    ) -> dict[str, "torch.Tensor"]:
        """Compute masked classification + intensity loss.

        Parameters
        ----------
        outputs:
            BiasHeadOutput from self.forward().
        targets:
            Dict with keys:
                'cls_targets' : (batch, n_biases) float 0/1
                'cls_mask'    : (batch, n_biases) bool
                'int_targets' : (batch, n_biases) long or float
                'int_mask'    : (batch, n_biases) bool

        Returns
        -------
        dict with 'cls_loss', 'int_loss', 'total_loss'.
        """
        return self.loss_fn(
            cls_logits=outputs.cls_logits,
            cls_targets=targets["cls_targets"],
            cls_mask=targets["cls_mask"],
            int_logits=outputs.int_logits,
            int_targets=targets["int_targets"],
            int_mask=targets["int_mask"],
        )

    def predict(
        self,
        hidden: "torch.Tensor",
        threshold: float = 0.5,
    ) -> dict[str, "torch.Tensor"]:
        """Inference-mode prediction returning a structured dictionary.

        Parameters
        ----------
        hidden:
            (batch, hidden_dim) pooled encoder representation.
        threshold:
            Decision threshold for converting classification probabilities
            to binary predictions (default 0.5).

        Returns
        -------
        dict with keys:
            'cls_probs'    : (batch, n_biases) – bias probabilities
            'cls_preds'    : (batch, n_biases) – binary predictions (0/1)
            'int_preds'    : (batch, n_biases) – ordinal intensity predictions
            'bias_names'   : list[str]
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                outputs = self.forward(hidden)
        finally:
            # Restore the caller's mode: predict() must not silently switch
            # a model that is being trained into eval mode (disables dropout).
            self.train(was_training)
        return {
            "cls_probs":  outputs.cls_probs,
            "cls_preds":  (outputs.cls_probs >= threshold).long(),
            "int_preds":  outputs.int_preds,
            "bias_names": self.bias_names,
        }

    def config(self) -> dict:
        """Constructor arguments needed to rebuild this head (stored in checkpoints)."""
        return {
            "bias_names": list(self.bias_names),
            "n_intensity_classes": self.n_intensity_classes,
            "intensity_mode": self.intensity_mode,
        }

    def extra_repr(self) -> str:
        return (
            f"bias_names={self.bias_names}, "
            f"n_intensity_classes={self.n_intensity_classes}, "
            f"intensity_mode={self.intensity_mode!r}"
        )
