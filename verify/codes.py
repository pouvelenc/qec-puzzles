"""Check matrices for the puzzles, as dense uint8 numpy arrays (rows: checks, columns: bits)."""
from __future__ import annotations

import itertools

import numpy as np


def repetition(d: int) -> np.ndarray:
    """Row of d bits; check i compares bits i and i+1."""
    return (np.eye(d - 1, d, dtype=np.uint8) ^ np.eye(d - 1, d, 1, dtype=np.uint8))


def all_errors(n: int) -> np.ndarray:
    """All 2^n errors as rows, bit 0 first (most significant)."""
    return ((np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.uint8)


def syndrome(H: np.ndarray, E: np.ndarray) -> np.ndarray:
    return (E.astype(np.int64) @ H.T.astype(np.int64)) % 2


def bits(s: str) -> np.ndarray:
    return np.array([int(c) for c in s], dtype=np.uint8)


def gf2_rank(A: np.ndarray) -> int:
    A = A.copy() % 2
    r = 0
    for c in range(A.shape[1]):
        piv = next((i for i in range(r, A.shape[0]) if A[i, c]), None)
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r


def prob(e, priors) -> float:
    e = np.asarray(e)
    return float(np.prod(np.where(e == 1, priors, 1 - priors)))
