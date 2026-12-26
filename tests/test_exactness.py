"""Cross-checks: the coset-enumerator formula against a brute-force state-vector
simulation of the d=3 code, plus basic consistency checks."""
import numpy as np
import pytest

from sccoh.surface_code import rotated_surface_code
from sccoh.enumerator import coset_weight_counts
from sccoh.noise import coherent_class_probs, twirled_class_probs, failure_rate
from sccoh.decoders import mwpm_recovery_classes


def popcount(a):
    return np.bitwise_count(np.asarray(a, dtype=np.uint64)).astype(np.int64)


def walsh_hadamard(psi, n):
    psi = psi.copy()
    for q in range(n):
        psi = psi.reshape(-1, 2, 1 << q)
        a, b = psi[:, 0, :].copy(), psi[:, 1, :].copy()
        psi[:, 0, :], psi[:, 1, :] = a + b, a - b
    return psi.reshape(-1) / np.sqrt(2 ** n)


def statevector_failure(code, theta, recovery_masks):
    """Encode |+_L>, apply prod_j exp(-i θ Z_j), measure X stabilizers, apply the
    decoder's Z correction and return Pr[X_L = -1]."""
    n = code.n
    b = np.arange(1 << n, dtype=np.uint64)
    psi = np.ones(1 << n, dtype=complex)                  # |+>^n (unnormalised)
    for zs in code.z_stabs:                               # project onto Z-stabilizer +1 space
        psi[popcount(b & np.uint64(zs)) & 1 == 1] = 0
    psi /= np.linalg.norm(psi)
    psi *= np.exp(-1j * theta * (n - 2 * popcount(b)))    # coherent rotation (diagonal)
    psi_h = walsh_hadamard(psi, n)                        # X basis: Z errors become bit flips
    syn = np.zeros(b.shape, dtype=np.int64)
    for k, xs in enumerate(code.x_stabs):
        syn |= (popcount(b & np.uint64(xs)) & 1) << k
    corrected = b ^ recovery_masks[syn].astype(np.uint64)
    flipped = popcount(corrected & np.uint64(code.x_logical)) & 1
    return float(np.sum(np.abs(psi_h) ** 2 * flipped))


@pytest.fixture(scope="module")
def d3():
    code = rotated_surface_code(3)
    return code, coset_weight_counts(code), mwpm_recovery_classes(code)


@pytest.mark.parametrize("theta", [0.03, 0.1, 0.25, 0.5])
def test_coherent_formula_matches_statevector(d3, theta):
    code, counts, (masks, classes) = d3
    exact = failure_rate(coherent_class_probs(counts, theta), classes)
    assert exact == pytest.approx(statevector_failure(code, theta, masks), abs=1e-12)


@pytest.mark.parametrize("theta", [0.05, 0.3])
def test_probabilities_normalised(d3, theta):
    _, counts, _ = d3
    assert coherent_class_probs(counts, theta).sum() == pytest.approx(1.0, abs=1e-12)
    assert twirled_class_probs(counts, theta).sum() == pytest.approx(1.0, abs=1e-12)


def test_mwpm_corrections_reproduce_syndrome(d3):
    code, _, (masks, _) = d3
    for s, r in enumerate(masks):
        syn = sum(((bin(int(r) & xs).count("1") & 1) << k) for k, xs in enumerate(code.x_stabs))
        assert syn == s


@pytest.mark.parametrize("d", [3, 5])
def test_low_noise_ratio_matches_coset_multiplicities(d):
    """At small θ, failures come from minimum-weight errors (weight t = (d+1)/2) in the
    wrong class. The k errors of one such coset share the phase (-i)^t and add coherently,
    giving k^2 p^t against k p^t for the twirled model, so the ratio tends to Σk²/Σk."""
    code = rotated_surface_code(d)
    counts = coset_weight_counts(code)
    _, classes = mwpm_recovery_classes(code)
    t = (d + 1) // 2
    k = counts[np.arange(counts.shape[0]), 1 - classes, t].astype(float)
    predicted = (k ** 2).sum() / k.sum()
    theta = 1e-4
    ratio = failure_rate(coherent_class_probs(counts, theta), classes) / \
        failure_rate(twirled_class_probs(counts, theta), classes)
    assert ratio == pytest.approx(predicted, rel=1e-4)
