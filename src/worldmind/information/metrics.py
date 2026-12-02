"""Information-theory metrics for discrete probability distributions."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _validate_distribution(
    probabilities: Sequence[float], *, name: str = "probabilities"
) -> tuple[float, ...]:
    """Validate a finite, non-negative distribution summing to one."""
    if not probabilities:
        raise ValueError(f"{name} must not be empty")
    values = tuple(float(value) for value in probabilities)
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"{name} must contain only finite values")
    if any(value < 0.0 for value in values):
        raise ValueError(f"{name} must not contain negative values")
    if not math.isclose(sum(values), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{name} must sum to 1")
    return values


def _validate_base(base: float) -> None:
    if not math.isfinite(base) or base <= 0.0 or math.isclose(base, 1.0):
        raise ValueError("base must be positive, finite, and different from 1")


def surprisal(probability: float, *, base: float = 2.0) -> float:
    """Return the information content -log_base(p) of one event."""
    _validate_base(base)
    p = float(probability)
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError("probability must be finite and between 0 and 1")
    return math.inf if p == 0.0 else -math.log(p, base)


def entropy(probabilities: Sequence[float], *, base: float = 2.0) -> float:
    """Return Shannon entropy in the requested logarithm base (bits by default)."""
    p = _validate_distribution(probabilities)
    _validate_base(base)
    return -sum(value * math.log(value, base) for value in p if value > 0.0)


def cross_entropy(
    target: Sequence[float],
    prediction: Sequence[float],
    *,
    base: float = 2.0,
) -> float:
    """Return cross-entropy H(target, prediction)."""
    p = _validate_distribution(target, name="target")
    q = _validate_distribution(prediction, name="prediction")
    _validate_base(base)
    if len(p) != len(q):
        raise ValueError("target and prediction must have the same length")
    if any(pi > 0.0 and qi == 0.0 for pi, qi in zip(p, q)):
        return math.inf
    return -sum(pi * math.log(qi, base) for pi, qi in zip(p, q) if pi > 0.0)


def kl_divergence(
    target: Sequence[float],
    prediction: Sequence[float],
    *,
    base: float = 2.0,
) -> float:
    """Return D_KL(target || prediction), in bits by default."""
    p = _validate_distribution(target, name="target")
    q = _validate_distribution(prediction, name="prediction")
    _validate_base(base)
    if len(p) != len(q):
        raise ValueError("target and prediction must have the same length")
    if any(pi > 0.0 and qi == 0.0 for pi, qi in zip(p, q)):
        return math.inf
    return sum(
        pi * math.log(pi / qi, base)
        for pi, qi in zip(p, q)
        if pi > 0.0
    )


def mutual_information(
    joint: Sequence[Sequence[float]], *, base: float = 2.0
) -> float:
    """Return I(X;Y) for a joint discrete probability table.

    Rows represent X outcomes and columns represent Y outcomes.
    """
    _validate_base(base)
    if not joint or not joint[0]:
        raise ValueError("joint distribution must be a non-empty matrix")
    width = len(joint[0])
    if any(len(row) != width for row in joint):
        raise ValueError("joint distribution must be rectangular")

    flat = _validate_distribution(
        [value for row in joint for value in row], name="joint"
    )
    height = len(joint)
    rows = [sum(flat[i * width : (i + 1) * width]) for i in range(height)]
    columns = [
        sum(flat[i * width + j] for i in range(height))
        for j in range(width)
    ]

    result = 0.0
    for i in range(height):
        for j in range(width):
            p_xy = flat[i * width + j]
            if p_xy > 0.0:
                result += p_xy * math.log(
                    p_xy / (rows[i] * columns[j]), base
                )
    return result
