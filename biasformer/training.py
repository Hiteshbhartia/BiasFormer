"""
biasformer.training
===================
Reproducible training / validation utilities for the Person 4 bias heads.

This module is deliberately ENCODER-AGNOSTIC.  It trains ``BiasHead`` on top
of any module that maps an input batch to a pooled ``(batch, hidden_dim)``
representation.  For the Person 4 real-data baseline we use a small MLP over
fixed, documented features (``FeatureEncoder``).  It is a placeholder for
Person 2's ModernBERT encoder, NOT a replacement: Person 5 swaps it for the
shared encoder (see ``docs/person4_bias_module.md`` → Integration).

Targets
-------
Labels are float arrays with NaN for "unassessable".  ``make_target_tensors``
turns them into (value, mask) tensor pairs so that unassessable entries never
contribute to the loss or the metrics.

Requires PyTorch.
"""

from __future__ import annotations

from biasformer.bias_schema import BIAS_NAMES, validate_bias_names

try:
    import torch
    import torch.nn as nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "biasformer.training requires PyTorch.\nInstall it with: pip install torch"
    ) from exc

import copy
import csv
import json
import logging
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from biasformer.bias_heads import BiasHead

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) RNGs and request
    deterministic kernels where PyTorch supports them."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - no GPU in CI
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def make_target_tensors(
    cls_labels: np.ndarray,
    int_labels: np.ndarray,
    device: "torch.device | str" = "cpu",
) -> dict[str, "torch.Tensor"]:
    """Convert (n, n_biases) float arrays with NaN = unassessable into the
    target dict expected by ``BiasHead.compute_loss``.

    Masked positions are filled with 0 so that the tensors contain no NaN
    (NaN * 0 = NaN would otherwise poison the loss even when masked).
    """
    cls = np.asarray(cls_labels, dtype=np.float32)
    inten = np.asarray(int_labels, dtype=np.float32)
    if cls.shape != inten.shape or cls.ndim != 2:
        raise ValueError(
            f"cls_labels and int_labels must both be (n, n_biases); got {cls.shape} and {inten.shape}"
        )
    cls_mask = ~np.isnan(cls)
    int_mask = ~np.isnan(inten)
    bad_cls = cls[cls_mask]
    if bad_cls.size and not np.isin(bad_cls, (0.0, 1.0)).all():
        raise ValueError("classification labels must be 0, 1 or NaN")
    bad_int = inten[int_mask]
    if bad_int.size and not (np.isin(bad_int, (0.0, 1.0, 2.0, 3.0, 4.0)).all()):
        raise ValueError("intensity labels must be integers 0..4 or NaN")
    return {
        "cls_targets": torch.as_tensor(np.where(cls_mask, cls, 0.0), dtype=torch.float32, device=device),
        "cls_mask": torch.as_tensor(cls_mask, dtype=torch.bool, device=device),
        "int_targets": torch.as_tensor(np.where(int_mask, inten, 0.0), dtype=torch.long, device=device),
        "int_mask": torch.as_tensor(int_mask, dtype=torch.bool, device=device),
    }


def positive_class_weights(cls_labels: np.ndarray, max_weight: float = 20.0) -> "torch.Tensor":
    """pos_weight = n_negative / n_positive per bias, computed on TRAINING
    labels only.  Biases with no valid or no positive labels get weight 1."""
    cls = np.asarray(cls_labels, dtype=float)
    weights = []
    for j in range(cls.shape[1]):
        col = cls[:, j][~np.isnan(cls[:, j])]
        n_pos = float((col == 1).sum())
        n_neg = float((col == 0).sum())
        weights.append(min(max_weight, n_neg / n_pos) if n_pos > 0 and n_neg > 0 else 1.0)
    return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class FeatureEncoder(nn.Module):
    """Small MLP producing a pooled representation from fixed features.

    Stand-in for Person 2's ModernBERT encoder in the Person 4 baseline.
    Any module with the same contract (input batch → (batch, hidden_dim))
    can replace it without touching ``BiasHead``.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.net(x)


class EncoderWithBiasHead(nn.Module):
    """encoder(x) → pooled hidden → BiasHead.  ``forward`` returns
    ``BiasHeadOutput``; ``compute_loss`` / ``predict`` delegate to the head."""

    def __init__(self, encoder: nn.Module, head: BiasHead) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x: "torch.Tensor"):
        return self.head(self.encoder(x))

    def compute_loss(self, outputs, targets):
        return self.head.compute_loss(outputs, targets)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    seed: int = 42
    hidden_dim: int = 64
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 50
    patience: int = 8
    classification_weight: float = 1.0
    intensity_weight: float = 1.0
    use_pos_weight: bool = True
    device: str = "cpu"
    #: Ordered bias outputs; None → one output per label column, using the
    #: original four names when there are four columns.
    bias_names: list[str] = field(default_factory=lambda: list(BIAS_NAMES))
    extra: dict[str, Any] = field(default_factory=dict)


def _iterate(n: int, batch_size: int, generator: "torch.Generator | None"):
    order = torch.randperm(n, generator=generator) if generator is not None else torch.arange(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


def run_epoch(
    model: EncoderWithBiasHead,
    X: "torch.Tensor",
    targets: dict[str, "torch.Tensor"],
    batch_size: int,
    optimizer: "torch.optim.Optimizer | None" = None,
    generator: "torch.Generator | None" = None,
) -> dict[str, float]:
    """One pass over (X, targets).  Trains when ``optimizer`` is given,
    otherwise evaluates under ``torch.no_grad``.  Returns losses averaged
    over batches weighted by their number of valid labels."""
    training = optimizer is not None
    model.train(training)
    sums = {"cls_loss": 0.0, "int_loss": 0.0, "total_loss": 0.0}
    weights = {"cls_loss": 0.0, "int_loss": 0.0, "total_loss": 0.0}
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for idx in _iterate(X.shape[0], batch_size, generator if training else None):
            batch_t = {k: v[idx] for k, v in targets.items()}
            out = model(X[idx])
            losses = model.compute_loss(out, batch_t)
            if training:
                optimizer.zero_grad()
                losses["total_loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            n_cls = float(batch_t["cls_mask"].sum())
            n_int = float(batch_t["int_mask"].sum())
            for key, w in (("cls_loss", n_cls), ("int_loss", n_int), ("total_loss", n_cls + n_int)):
                if w > 0:
                    sums[key] += float(losses[key].detach()) * w
                    weights[key] += w
    return {k: (sums[k] / weights[k] if weights[k] > 0 else float("nan")) for k in sums}


@torch.no_grad()
def predict_arrays(model: EncoderWithBiasHead, X: "torch.Tensor", batch_size: int = 1024) -> dict[str, np.ndarray]:
    """Eval-mode predictions as NumPy arrays (probabilities, 0/1, 0–4)."""
    was_training = model.training
    model.eval()
    probs, levels = [], []
    for idx in _iterate(X.shape[0], batch_size, None):
        out = model(X[idx])
        probs.append(out.cls_probs.cpu())
        levels.append(out.int_preds.cpu().float())
    model.train(was_training)
    p = torch.cat(probs).numpy()
    return {"cls_probs": p, "cls_preds": (p >= 0.5).astype(float), "int_preds": torch.cat(levels).numpy()}


def fit(
    X_train: np.ndarray,
    y_train_cls: np.ndarray,
    y_train_int: np.ndarray,
    X_val: np.ndarray,
    y_val_cls: np.ndarray,
    y_val_int: np.ndarray,
    config: TrainConfig,
) -> tuple[EncoderWithBiasHead, list[dict[str, float]]]:
    """Train FeatureEncoder + BiasHead with early stopping on validation
    total loss.  Returns the best-validation model and per-epoch history."""
    set_seed(config.seed)
    device = torch.device(config.device)
    Xtr = torch.as_tensor(np.asarray(X_train, dtype=np.float32), device=device)
    Xva = torch.as_tensor(np.asarray(X_val, dtype=np.float32), device=device)
    t_tr = make_target_tensors(y_train_cls, y_train_int, device)
    t_va = make_target_tensors(y_val_cls, y_val_int, device)

    validate_bias_names(config.bias_names)
    for labels in (y_train_cls, y_train_int, y_val_cls, y_val_int):
        if np.asarray(labels).ndim != 2 or np.asarray(labels).shape[1] != 4:
            raise ValueError("Training requires four ordered label/intensity columns")
    n_out = 4
    if config.bias_names is not None and len(config.bias_names) != n_out:
        raise ValueError(f"config.bias_names has {len(config.bias_names)} names for {n_out} label columns")
    pos_weight = positive_class_weights(y_train_cls) if config.use_pos_weight else None
    encoder = FeatureEncoder(Xtr.shape[1], config.hidden_dim, config.dropout)
    head = BiasHead(
        hidden_dim=config.hidden_dim,
        n_biases=n_out,
        bias_names=config.bias_names,
        cls_dropout=config.dropout,
        int_dropout=config.dropout,
        classification_weight=config.classification_weight,
        intensity_weight=config.intensity_weight,
        pos_weight=pos_weight,
    )
    model = EncoderWithBiasHead(encoder, head).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    gen = torch.Generator().manual_seed(config.seed)

    history: list[dict[str, float]] = []
    best_state, best_val, bad_epochs = None, float("inf"), 0
    for epoch in range(1, config.max_epochs + 1):
        tr = run_epoch(model, Xtr, t_tr, config.batch_size, optimizer, gen)
        va = run_epoch(model, Xva, t_va, config.batch_size)
        history.append({
            "epoch": epoch,
            **{f"train_{k}": v for k, v in tr.items()},
            **{f"val_{k}": v for k, v in va.items()},
        })
        logger.info("epoch %d  train=%.4f  val=%.4f", epoch, tr["total_loss"], va["total_loss"])
        if va["total_loss"] < best_val - 1e-6:
            best_val, bad_epochs = va["total_loss"], 0
            best_state = copy.deepcopy(model.state_dict())
            history[-1]["is_best"] = 1
        else:
            bad_epochs += 1
            history[-1]["is_best"] = 0
            if bad_epochs >= config.patience:
                logger.info("early stopping at epoch %d", epoch)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


def save_history_csv(history: list[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(history[0].keys()) if history else []
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def bias_specific_targets(labels, intensities, bias: str):
    """Keep four outputs while masking every task except the selected bias."""
    if bias not in BIAS_NAMES:
        raise ValueError("Unknown bias")
    labels, intensities = np.asarray(labels, dtype=float).reshape(-1), np.asarray(intensities, dtype=float).reshape(-1)
    if labels.shape != intensities.shape:
        raise ValueError("Label/intensity length mismatch")
    yc = np.full((len(labels), 4), np.nan)
    yi = np.full_like(yc, np.nan)
    index = BIAS_NAMES.index(bias)
    yc[:, index], yi[:, index] = labels, intensities
    return yc, yi


def save_checkpoint(model: EncoderWithBiasHead, config: TrainConfig, path: Path, extra: dict | None = None) -> None:
    validate_bias_names(model.head.bias_names, model.head.n_biases)
    config.bias_names = validate_bias_names(config.bias_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": asdict(config),
        "head_config": model.head.config(),
        "in_dim": model.encoder.net[0].in_features,
        "extra": extra or {},
    }, path)


def load_checkpoint(path: Path, map_location: str = "cpu") -> tuple[EncoderWithBiasHead, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ckpt["config"]
    # Checkpoints written before bias_names existed are four-bias models.
    head_cfg = ckpt.get("head_config") or {"bias_names": cfg.get("bias_names") or
                                          ["anchoring", "framing", "confirmation", "overconfidence"]}
    names = validate_bias_names(head_cfg["bias_names"])
    validate_bias_names(cfg.get("bias_names"))
    encoder = FeatureEncoder(ckpt["in_dim"], cfg["hidden_dim"], cfg["dropout"])
    head = BiasHead(hidden_dim=cfg["hidden_dim"], cls_dropout=cfg["dropout"], int_dropout=cfg["dropout"],
                    classification_weight=cfg["classification_weight"],
                    intensity_weight=cfg["intensity_weight"],
                    bias_names=names,
                    pos_weight=torch.ones(len(names)) if cfg["use_pos_weight"] else None)
    model = EncoderWithBiasHead(encoder, head)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    def _clean(o):
        # NaN/inf are not valid JSON: emit null instead.
        if isinstance(o, float):
            return o if np.isfinite(o) else None
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        return o

    path.write_text(json.dumps(_clean(obj), indent=2, default=_default, allow_nan=False), encoding="utf-8")
