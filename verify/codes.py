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


# ---------------------------------------------------------------- toric code
# Bits on edges, checks on vertices of an L x L torus. Vertex (r, c) has index r*L + c.
# Edge h(r, c) joins (r, c) to (r, c+1); edge v(r, c) joins (r, c) to (r+1, c) (indices mod L).

def h_edge(L, r, c):
    return 2 * ((r % L) * L + (c % L))


def v_edge(L, r, c):
    return 2 * ((r % L) * L + (c % L)) + 1


def toric(L: int) -> np.ndarray:
    H = np.zeros((L * L, 2 * L * L), dtype=np.uint8)
    for r in range(L):
        for c in range(L):
            H[r * L + c, h_edge(L, r, c)] = 1
            H[r * L + (c + 1) % L, h_edge(L, r, c)] = 1
            H[r * L + c, v_edge(L, r, c)] = 1
            H[((r + 1) % L) * L + c, v_edge(L, r, c)] = 1
    return H


def toric_faces(L: int) -> np.ndarray:
    """Face (r, c) has corners (r, c), (r, c+1), (r+1, c), (r+1, c+1)."""
    F = np.zeros((L * L, 2 * L * L), dtype=np.uint8)
    for r in range(L):
        for c in range(L):
            for e in (h_edge(L, r, c), h_edge(L, r + 1, c), v_edge(L, r, c), v_edge(L, r, c + 1)):
                F[r * L + c, e] = 1
    return F


def toric_logicals(L: int) -> np.ndarray:
    """Row 0: the cut of horizontal edges h(r, 0), which detects loops winding horizontally.
    Row 1: the cut of vertical edges v(0, c), which detects loops winding vertically."""
    Lg = np.zeros((2, 2 * L * L), dtype=np.uint8)
    for r in range(L):
        Lg[0, h_edge(L, r, 0)] = 1
    for c in range(L):
        Lg[1, v_edge(L, 0, c)] = 1
    return Lg


def edge_set(L, edges) -> np.ndarray:
    """edges: iterable of ('h'|'v', r, c)."""
    e = np.zeros(2 * L * L, dtype=np.uint8)
    for kind, r, c in edges:
        e[(h_edge if kind == "h" else v_edge)(L, r, c)] ^= 1
    return e


# ---------------------------------------------------------------- planar code
# Checks (r, c) in R rows and C columns. Horizontal edges h(r, k), k = 0..C: k = 0 is the
# left boundary edge into (r, 0), k = C the right boundary edge out of (r, C-1), and
# otherwise h(r, k) joins (r, k-1) and (r, k). Vertical edges v(r, c) join (r, c), (r+1, c).
# The observable is the parity of left boundary edges: it detects left-right crossings.

def planar_index(C, R):
    idx = {}
    for r in range(R):
        for k in range(C + 1):
            idx[("h", r, k)] = len(idx)
    for r in range(R - 1):
        for c in range(C):
            idx[("v", r, c)] = len(idx)
    return idx


def planar(C: int, R: int):
    idx = planar_index(C, R)
    H = np.zeros((R * C, len(idx)), dtype=np.uint8)
    for (kind, r, k), j in idx.items():
        if kind == "h":
            if k > 0:
                H[r * C + k - 1, j] = 1
            if k < C:
                H[r * C + k, j] = 1
        else:
            H[r * C + k, j] = 1
            H[(r + 1) * C + k, j] = 1
    Lg = np.zeros((1, len(idx)), dtype=np.uint8)
    for r in range(R):
        Lg[0, idx[("h", r, 0)]] = 1
    return H, Lg, idx


def planar_enumerator(C: int, R: int, lit: set) -> np.ndarray:
    """Exact weight enumerator of the errors consistent with a syndrome, split by logical class.

    `lit` is the set of unsatisfied checks (r, c).
    Returns A with A[k, a, b] = number of consistent errors in logical class k (observable parity)
    that use a horizontal and b vertical edges. A transfer matrix over rows: the state
    is the set of vertical edges leaving the current row downwards.
    """
    nh, nv = R * (C + 1), (R - 1) * C
    zero = lambda: np.zeros((2, nh + 1, nv + 1), dtype=np.int64)
    states = {0: zero()}
    states[0][0, 0, 0] = 1
    for r in range(R):
        new = {}
        for up, poly in states.items():
            for hor in range(2 ** (C + 1)):
                hb = [(hor >> k) & 1 for k in range(C + 1)]
                down, ok = 0, True
                for c in range(C):
                    par = hb[c] ^ hb[c + 1] ^ ((up >> c) & 1) ^ (1 if (r, c) in lit else 0)
                    if par:
                        if r == R - 1:
                            ok = False
                            break
                        down |= 1 << c
                if not ok:
                    continue
                a, b, cls = sum(hb), bin(down).count("1"), hb[0]
                shifted = zero()
                src = np.roll(poly, cls, axis=0)
                shifted[:, a:, b:] = src[:, : nh + 1 - a, : nv + 1 - b]
                new[down] = new.get(down, zero()) + shifted
        states = new
    return states.get(0, zero())


def class_probs(A: np.ndarray, p: float, q: float | None = None) -> np.ndarray:
    """P(class and syndrome) from an enumerator, with p for horizontal and q for vertical edges."""
    q = p if q is None else q
    nh, nv = A.shape[1] - 1, A.shape[2] - 1
    a = np.arange(nh + 1)[:, None]
    b = np.arange(nv + 1)[None, :]
    w = (p ** a) * ((1 - p) ** (nh - a)) * (q ** b) * ((1 - q) ** (nv - b))
    return np.array([float((A[k].astype(float) * w).sum()) for k in range(2)])


# ---------------------------------------------------------------- repetition code in time
def repetition_rounds(n: int, rounds: int, flips=(), misreads=(), mid_flips=()):
    """Simulate a bit-flip repetition code of n bits measured for `rounds` rounds.

    Each round, check i is measured with an ancilla that first reads bit i (step A)
    and then bit i+1 (step B). flips: (t, j) flips bit j just before round t;
    mid_flips: (t, j) flips bit j between steps A and B of round t; misreads: (t, i)
    is a measurement error that flips the reported outcome of check i in round t. A final perfect round, computed
    from the data, closes the experiment. Returns the set of detection events (t, i),
    where detector (t, i) compares round t with round t-1 (round 0 is all zero).
    """
    b = np.zeros(n, dtype=np.uint8)
    prev = np.zeros(n - 1, dtype=np.uint8)
    lit = set()
    for t in range(1, rounds + 2):
        for (tt, j) in flips:
            if tt == t:
                b[j] ^= 1
        if t == rounds + 1:
            m = b[:-1] ^ b[1:]
        else:
            a = b[:-1].copy()                     # step A: check i reads bit i
            for (tt, j) in mid_flips:
                if tt == t:
                    b[j] ^= 1
            a ^= b[1:]                            # step B: check i reads bit i+1
            m = a.copy()
            for (tt, i) in misreads:
                if tt == t:
                    m[i] ^= 1
        for i in np.flatnonzero(m ^ prev):
            lit.add((t, int(i)))
        prev = m
    return lit
