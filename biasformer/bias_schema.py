"""Canonical output and target contract for the four-bias framework."""

BIAS_NAMES = ("anchoring", "framing", "confirmation", "overconfidence")
N_BIASES = len(BIAS_NAMES)
N_INTENSITY_CLASSES = 5
LABEL_COLUMNS = tuple(f"bias_{name}" for name in BIAS_NAMES)
INTENSITY_COLUMNS = tuple(f"bias_{name}_intensity" for name in BIAS_NAMES)


def validate_bias_names(names=None, n_biases=None):
    """Reject subsets, reordered targets and extra outputs."""
    if n_biases is not None and n_biases != N_BIASES:
        raise ValueError(f"Exactly {N_BIASES} bias outputs are required")
    if names is not None and tuple(names) != BIAS_NAMES:
        raise ValueError(f"Bias order must be {BIAS_NAMES}")
    return list(BIAS_NAMES)
