"""Coset weight enumerator for Z errors.

For every Z-error pattern E on the n data qubits we record
  s(E): its X-stabilizer syndrome,
  c(E): parity of |E ∩ supp(X_L)|  (a logical-class label: two errors with the
        same syndrome differ by a stabilizer, c unchanged, or by a stabilizer
        times Z_L, c flipped),
  w(E): its Hamming weight.
N[s, c, w] counts the errors with each (s, c, w). Both noise models below depend
on E only through (s, c, w), so this one table gives exact results for every
rotation angle.
"""
from pathlib import Path
import numpy as np

from .surface_code import RotatedSurfaceCode

CHUNK = 1 << 22


def coset_weight_counts(code: RotatedSurfaceCode, cache_dir: str | None = None) -> np.ndarray:
    n, m = code.n, len(code.x_stabs)
    if cache_dir is not None:
        path = Path(cache_dir) / f"counts_d{code.d}.npy"
        if path.exists():
            return np.load(path)

    size = (1 << m) * 2 * (n + 1)
    counts = np.zeros(size, dtype=np.int64)
    stab_masks = [np.uint64(s) for s in code.x_stabs]
    xl = np.uint64(code.x_logical)
    total = 1 << n
    for start in range(0, total, CHUNK):
        e = np.arange(start, min(start + CHUNK, total), dtype=np.uint64)
        syn = np.zeros(e.shape, dtype=np.int64)
        for k, sm in enumerate(stab_masks):
            syn |= (np.bitwise_count(e & sm).astype(np.int64) & 1) << k
        cls = np.bitwise_count(e & xl).astype(np.int64) & 1
        w = np.bitwise_count(e).astype(np.int64)
        counts += np.bincount((syn * 2 + cls) * (n + 1) + w, minlength=size)
    counts = counts.reshape(1 << m, 2, n + 1)
    assert counts.sum() == total

    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.save(path, counts)
    return counts
