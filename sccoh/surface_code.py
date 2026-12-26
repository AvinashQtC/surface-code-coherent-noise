"""Rotated surface code layout: X/Z stabilizers and logical operators as bitmasks."""
from dataclasses import dataclass
import numpy as np


@dataclass
class RotatedSurfaceCode:
    d: int
    n: int
    x_stabs: list   # bitmasks of X-type stabilizers (detect Z errors)
    z_stabs: list   # bitmasks of Z-type stabilizers (detect X errors)
    x_logical: int  # bitmask of X_L (anticommutes with Z_L)
    z_logical: int  # bitmask of Z_L

    def h_x(self) -> np.ndarray:
        """Parity-check matrix of the X stabilizers (rows) over data qubits (columns)."""
        return np.array([[(m >> q) & 1 for q in range(self.n)] for m in self.x_stabs], dtype=np.uint8)


def _mask(qubits, d):
    m = 0
    for r, c in qubits:
        m |= 1 << (r * d + c)
    return m


def _overlap_parity(a: int, b: int) -> int:
    return bin(a & b).count("1") & 1


def rotated_surface_code(d: int) -> RotatedSurfaceCode:
    if d < 3 or d % 2 == 0:
        raise ValueError("d must be an odd integer >= 3")
    x_stabs, z_stabs = [], []
    for i in range(-1, d):
        for j in range(-1, d):
            qubits = [(r, c) for r in (i, i + 1) for c in (j, j + 1) if 0 <= r < d and 0 <= c < d]
            kind = "X" if (i + j) % 2 == 0 else "Z"
            if len(qubits) == 4:
                (x_stabs if kind == "X" else z_stabs).append(_mask(qubits, d))
            elif len(qubits) == 2:
                # X-type weight-2 checks on the top/bottom edges, Z-type on the left/right edges
                if kind == "X" and i in (-1, d - 1):
                    x_stabs.append(_mask(qubits, d))
                elif kind == "Z" and j in (-1, d - 1):
                    z_stabs.append(_mask(qubits, d))

    n = d * d
    assert len(x_stabs) == len(z_stabs) == (n - 1) // 2, "wrong stabilizer count"
    for a in x_stabs:
        for b in z_stabs:
            assert _overlap_parity(a, b) == 0, "X and Z stabilizers must commute"

    row0 = _mask([(0, c) for c in range(d)], d)
    col0 = _mask([(r, 0) for r in range(d)], d)
    # Z_L must commute with every X stabilizer; X_L with every Z stabilizer.
    z_logical = next(m for m in (row0, col0) if all(_overlap_parity(m, s) == 0 for s in x_stabs))
    x_logical = next(m for m in (row0, col0) if all(_overlap_parity(m, s) == 0 for s in z_stabs))
    assert _overlap_parity(x_logical, z_logical) == 1, "logicals must anticommute"
    return RotatedSurfaceCode(d, n, x_stabs, z_stabs, x_logical, z_logical)
