"""Information-theory metrics for discrete probability distributions."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _validate_distribution(
    probabilities: Sequence[float], *, name: str = "probabilities"
) -> tuple[float, ...]:
    """Validate and return a normalized-to-one discrete distribution.

    Zero-probability events are allowed. Values are not silently normalized:
    the supplied probabilities must sum to one within a small tolerance.
    """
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


def entropy(probabilities: Sequence[float], *, base: float = 2.0) -> float:
    """Return Shannon entropy in the requested logarithm base (bits by default)."""
    p = _validate_distribution(probabilities)
    if not math.isfinite(base) or base <= 0.0 or math.isclose(base, 1.0):
        raise ValueError("base must be positive, finite, and different from 1")
    return -sum(value * math.log(value, base) for value in p if value > 0.0)


def cross_entropy(
    target: Sequence[float],
    prediction: Sequence[float],
    *,
    base: float = 2.0,
) -> float:
    """Return cross-entropy H(target, prediction).

    A positive target probability paired with a zero prediction has infinite
    cross-entropy, as required by the mathematical definition.
    """
    p = _validate_distribution(target, name="target")
    q = _validate_distribution(prediction, name="prediction")
    if len(p) != len(q):
        raise ValueError("target and prediction must have the same length")
    if not math.isfinite(base) or base <= 0.0 or math.isclose(base, 1.0):
        raise ValueError("base must be positive, finite, and different from 1")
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
    if len(p) != len(q):
        raise ValueError("target and prediction must have the same length")
    if not math.isfinite(base) or base <= 0.0 or math.isclose(base, 1.0):
        raise ValueError("base must be positive, finite, and different from 1")
    if any(pi > 0.0 and qi == 0.0 for pi, qi in zip(p, q)):
        return math.inf
    return sum(
        pi * math.log(pi / qi, base)
        for pi, qi in zip(p, q)
        if pi > 0.0
    )
