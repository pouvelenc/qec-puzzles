"""Ordered statistics decoding of order 0 (OSD-0), small and readable, over GF(2)."""
from __future__ import annotations

import numpy as np


def osd0(H, syndrome, marginals):
    """Explain the syndrome with the least reliable independent columns of H.

    Columns are taken in order of increasing marginal (most likely flipped first,
    stable for ties); a column is kept if it is not a sum of columns kept before.
    The syndrome is then solved on the kept columns, and every other bit is 0.
    Returns (decision, kept columns in order).
    """
    H = np.asarray(H, dtype=np.uint8) % 2
    s = np.asarray(syndrome, dtype=np.uint8) % 2
    order = np.argsort(np.asarray(marginals, dtype=float), kind="stable")
    rows = H.shape[0]
    basis = []                       # reduced vectors (pivot row, vector, combination of kept columns)
    kept = []
    for j in order:
        v = H[:, j].copy()
        comb = np.zeros(H.shape[1], dtype=np.uint8)
        comb[j] = 1
        for piv, bv, bc in basis:
            if v[piv]:
                v ^= bv
                comb ^= bc
        if v.any():
            basis.append((int(np.flatnonzero(v)[0]), v, comb))
            kept.append(int(j))
        if len(kept) == rows:
            break
    # express s in the basis
    v = s.copy()
    e = np.zeros(H.shape[1], dtype=np.uint8)
    for piv, bv, bc in basis:
        if v[piv]:
            v ^= bv
            e ^= bc
    if v.any():
        raise ValueError("the syndrome is not in the column space of H")
    return e, kept
