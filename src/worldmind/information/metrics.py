"""Information-theory metrics for discrete probability distributions."""
from __future__ import annotations
import math
from collections.abc import Sequence


def _validate_distribution(probabilities: Sequence[float], *, name: str="probabilities") -> tuple[float,...]:
    if not probabilities:
        raise ValueError(f"{name} must not be empty")
    values=tuple(float(v) for v in probabilities)
    if any(not math.isfinite(v) for v in values):
        raise ValueError(f"{name} must contain only finite values")
    if any(v<0 for v in values):
        raise ValueError(f"{name} must not contain negative values")
    if not math.isclose(sum(values),1.0,rel_tol=1e-9,abs_tol=1e-12):
        raise ValueError(f"{name} must sum to 1")
    return values


def _validate_base(base: float) -> None:
    if not math.isfinite(base) or base<=0 or math.isclose(base,1.0):
        raise ValueError("base must be positive, finite, and different from 1")


def surprisal(probability: float, *, base: float=2.0) -> float:
    """Return the information content -log_base(p) of one event."""
    _validate_base(base)
    p=float(probability)
    if not math.isfinite(p) or not 0<=p<=1:
        raise ValueError("probability must be finite and between 0 and 1")
    return math.inf if p==0 else -math.log(p,base)


def entropy(probabilities: Sequence[float], *, base: float=2.0) -> float:
    """Return Shannon entropy in the requested logarithm base (bits by default)."""
    p=_validate_distribution(probabilities)
    _validate_base(base)
    return -sum(v*math.log(v,base) for v in p if v>0)


def cross_entropy(target: Sequence[float], prediction: Sequence[float], *, base: float=2.0) -> float:
    """Return cross-entropy H(target, prediction)."""
    p=_validate_distribution(target,name="target")
    q=_validate_distribution(prediction,name="prediction")
    _validate_base(base)
    if len(p)!=len(q):
        raise ValueError("target and prediction must have the same length")
    if any(a>0 and b==0 for a,b in zip(p,q)):
        return math.inf
    return -sum(a*math.log(b,base) for a,b in zip(p,q) if a>0)


def kl_divergence(target: Sequence[float], prediction: Sequence[float], *, base: float=2.0) -> float:
    """Return D_KL(target || prediction), in bits by default."""
    p=_validate_distribution(target,name="target")
    q=_validate_distribution(prediction,name="prediction")
    _validate_base(base)
    if len(p)!=len(q):
        raise ValueError("target and prediction must have the same length")
    if any(a>0 and b==0 for a,b in zip(p,q)):
        return math.inf
    return sum(a*math.log(a/b,base) for a,b in zip(p,q) if a>0)


def mutual_information(joint: Sequence[Sequence[float]], *, base: float=2.0) -> float:
    """Return I(X;Y) for a joint distribution; rows are X, columns are Y."""
    _validate_base(base)
    if not joint or not joint[0]:
        raise ValueError("joint distribution must be a non-empty matrix")
    width=len(joint[0])
    if any(len(row)!=width for row in joint):
        raise ValueError("joint distribution must be rectangular")
    flat=_validate_distribution([v for row in joint for v in row],name="joint")
    height=len(joint)
    px=[sum(flat[i*width:(i+1)*width]) for i in range(height)]
    py=[sum(flat[i*width+j] for i in range(height)) for j in range(width)]
    total=0.0
    for i in range(height):
        for j in range(width):
            pxy=flat[i*width+j]
            if pxy>0:
                total += pxy*math.log(pxy/(px[i]*py[j]),base)
    return total
