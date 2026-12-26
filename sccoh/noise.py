"""Exact syndrome/logical-class statistics for coherent and Pauli-twirled Z noise.

Coherent model: U = prod_j exp(-i θ Z_j) acting on a logical state.
Expanding the product, U = sum_E cos(θ)^(n-|E|) (-i sin θ)^|E| Z^E. After a perfect
X-stabilizer measurement with outcome s, all errors in the same logical class
act identically on the code space, so their amplitudes add:
    A[s, c] = sum_w N[s, c, w] cos(θ)^(n-w) (-i sin θ)^w,
and the joint probability is P[s, c] = |A[s, c]|^2. This interference is the
difference from the stochastic model.

Twirled model: each qubit independently suffers Z with probability p = sin^2 θ
(the Pauli twirl of exp(-i θ Z)), so P[s, c] = sum_w N[s, c, w] p^w (1-p)^(n-w).
"""
import numpy as np


def coherent_class_probs(counts: np.ndarray, theta: float) -> np.ndarray:
    n = counts.shape[2] - 1
    w = np.arange(n + 1)
    amp_w = np.cos(theta) ** (n - w) * (-1j * np.sin(theta)) ** w
    amplitudes = counts.astype(np.float64) @ amp_w
    return np.abs(amplitudes) ** 2


def twirled_class_probs(counts: np.ndarray, theta: float) -> np.ndarray:
    n = counts.shape[2] - 1
    w = np.arange(n + 1)
    p = np.sin(theta) ** 2
    prob_w = p ** w * (1 - p) ** (n - w)
    return counts.astype(np.float64) @ prob_w


def failure_rate(class_probs: np.ndarray, recovery_class: np.ndarray) -> float:
    """Logical failure: the error's class differs from the class of the decoder's recovery."""
    s = np.arange(class_probs.shape[0])
    return float(class_probs[s, 1 - recovery_class].sum())


def optimal_failure_rate(class_probs: np.ndarray) -> float:
    """Best any decoder can do: pick the more likely logical class for each syndrome."""
    return float(class_probs.min(axis=1).sum())
