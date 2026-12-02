"""Information-theoretic utilities for discrete probability distributions."""

from .metrics import (
    cross_entropy,
    entropy,
    kl_divergence,
    mutual_information,
    surprisal,
)

__all__ = [
    "surprisal",
    "entropy",
    "cross_entropy",
    "kl_divergence",
    "mutual_information",
]
