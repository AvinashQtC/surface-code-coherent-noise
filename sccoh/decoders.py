"""Minimum-weight perfect matching decoder, tabulated over every syndrome."""
import numpy as np
import pymatching

from .surface_code import RotatedSurfaceCode


def mwpm_recovery_classes(code: RotatedSurfaceCode) -> tuple[np.ndarray, np.ndarray]:
    """Return (recovery bitmask, recovery logical class) for every syndrome index."""
    m = len(code.x_stabs)
    matching = pymatching.Matching(code.h_x())
    syndromes = ((np.arange(1 << m)[:, None] >> np.arange(m)) & 1).astype(np.uint8)
    corrections = matching.decode_batch(syndromes)
    masks = corrections.astype(np.int64) @ (1 << np.arange(code.n, dtype=np.int64))
    xl_bits = np.array([(code.x_logical >> q) & 1 for q in range(code.n)])
    classes = (corrections.astype(np.int64) @ xl_bits) & 1
    return masks, classes
