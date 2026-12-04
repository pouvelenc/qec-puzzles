"""Days 6-12: strings and loops on the toric and planar codes."""
import itertools
import os
from math import comb

import numpy as np
import pytest

from verify.codes import (all_errors, class_probs, edge_set, gf2_rank, planar, planar_enumerator,
                          syndrome, toric, toric_faces, toric_logicals)

slow = pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="slow; set RUN_SLOW=1")


def weights(A, k):
    W = np.zeros(A.shape[1] + A.shape[2], dtype=np.int64)
    for a in range(A.shape[1]):
        for b in range(A.shape[2]):
            W[a + b] += A[k, a, b]
    return W


def explanations_up_to(H, target, wmax):
    """Count explanations of weight <= wmax by brute force over small subsets."""
    Hc = H.astype(np.int64)
    out = {}
    for w in range(1, wmax + 1):
        out[w] = sum(1 for s in itertools.combinations(range(H.shape[1]), w)
                     if ((Hc[:, list(s)].sum(1) % 2) == target).all())
    return out


# ---------------------------------------------------------------- day 6
def test_day06():
    L = 5
    H = toric(L)
    e = edge_set(L, [("h", 2, 1), ("h", 2, 2), ("v", 2, 2), ("h", 0, 4), ("v", 0, 0)])
    lit = {divmod(int(i), L) for i in np.flatnonzero(syndrome(H, e[None])[0])}
    assert lit == {(0, 4), (1, 0), (2, 1), (2, 2), (2, 3), (3, 2)}
    t = np.zeros(L * L, dtype=np.uint8); t[[6, 18]] = 1
    assert explanations_up_to(H, t, 4) == {1: 0, 2: 0, 3: 0, 4: 6}
    # snippet numbering: h(r,c) = 2(5r+c), v(r,c) = 2(5r+c)+1
    assert [2 * 11, 2 * 12, 2 * 12 + 1, 2 * 4, 1] == [int(np.flatnonzero(edge_set(L, [k]))[0]) for k in
                                                     [("h", 2, 1), ("h", 2, 2), ("v", 2, 2), ("h", 0, 4), ("v", 0, 0)]]


# ---------------------------------------------------------------- day 7
def test_day07():
    L = 5
    F, H = toric_faces(L), toric(L)
    assert gf2_rank(F) == 24 and (F.sum(0) % 2 == 0).all()
    loop = edge_set(L, [("h", 1, 1), ("h", 1, 2), ("v", 1, 3), ("v", 2, 3),
                        ("v", 1, 1), ("v", 2, 1), ("h", 3, 1), ("h", 3, 2)])
    block = F[[1 * L + 1, 1 * L + 2, 2 * L + 1, 2 * L + 2]].sum(0) % 2
    assert (block == loop).all() and not syndrome(H, loop[None]).any()


# ---------------------------------------------------------------- day 8
def test_day08():
    L = 5
    H, F, Lg = toric(L), toric_faces(L), toric_logicals(L)
    loop = edge_set(L, [("h", 2, c) for c in range(L)])
    assert not syndrome(H, loop[None]).any()
    assert gf2_rank(np.vstack([F, loop])) == gf2_rank(F) + 1
    assert (syndrome(Lg, F) == 0).all() and syndrome(Lg, loop[None])[0, 0] == 1
    Hc = H.astype(np.int64)
    w5 = [s for s in itertools.combinations(range(2 * L * L), 5) if not (Hc[:, list(s)].sum(1) % 2).any()]
    assert len(w5) == 10
    assert not any(not (Hc[:, list(s)].sum(1) % 2).any() for s in itertools.combinations(range(2 * L * L), 3))


# ---------------------------------------------------------------- day 9
def test_day09():
    L = 3
    H, Lg = toric(L), toric_logicals(L)
    assert gf2_rank(H) == 8
    E = all_errors(2 * L * L)
    S, O = syndrome(H, E), syndrome(Lg, E)
    s = np.zeros(9, dtype=np.uint8); s[[0, 1]] = 1
    sel = (S == s).all(1)
    assert sel.sum() == 1024
    ref = syndrome(Lg, edge_set(L, [("h", 0, 0)])[None])[0]
    got = {}
    for cls in itertools.product([0, 1], repeat=2):
        m = ((O[sel] ^ ref) == cls).all(1)
        w = E[sel][m].sum(1)
        got[cls] = (int(m.sum()), int(w.min()), int((w == w.min()).sum()))
    assert got == {(0, 0): (256, 1, 1), (1, 0): (256, 2, 1), (0, 1): (256, 4, 7), (1, 1): (256, 5, 17)}


# ---------------------------------------------------------------- day 10
def test_day10():
    H, Lg, idx = planar(4, 5)
    assert H.shape == (20, 41) and gf2_rank(H) == 20
    A = planar_enumerator(4, 5, {(2, 1)})
    W = [weights(A, k) for k in range(2)]
    assert (np.flatnonzero(W[1])[0], W[1][2]) == (2, 1)      # to the left boundary
    assert np.flatnonzero(W[0])[0] == 3                       # to the right boundary
    A0 = planar_enumerator(4, 5, set())
    W1 = weights(A0, 1)
    assert np.flatnonzero(W1)[0] == 5 and W1[5] == 5 and W1[6] == 32
    W0 = weights(A0, 0)
    assert W0[3] == 8                                         # three-edge boundary faces, 4 per side
    assert 5 * comb(5, 3) == 50


@slow
def test_day10_ties():
    """Every weight-3 error: 50 fool the decoder for certain, 400 tie (11 minutes)."""
    C, R = 4, 5
    H, Lg, _ = planar(C, R)
    cache, strict, ties = {}, 0, 0
    for s in itertools.combinations(range(H.shape[1]), 3):
        e = np.zeros(H.shape[1], dtype=np.uint8); e[list(s)] = 1
        key = tuple(syndrome(H, e[None])[0])
        if key not in cache:
            A = planar_enumerator(C, R, {divmod(i, C) for i, x in enumerate(key) if x})
            cache[key] = [np.flatnonzero(weights(A, k))[0] for k in range(2)]
        t = syndrome(Lg, e[None])[0, 0]
        strict += cache[key][1 - t] < cache[key][t]
        ties += cache[key][1 - t] == cache[key][t]
    assert (strict, ties) == (50, 400)


# ---------------------------------------------------------------- day 11
def test_day11():
    A = planar_enumerator(6, 7, {(1, 2), (4, 4)})
    join, bound = weights(A, 0), weights(A, 1)
    assert (join[5], bound[5], bound[6]) == (10, 1, 10) and join[:5].sum() == 0 and bound[:5].sum() == 0
    r = [class_probs(A, p) for p in (0.001, 0.01)]
    assert [round(x[0] / x[1], 1) for x in r] == [9.9, 9.1]
    B = planar_enumerator(6, 7, {(1, 2), (5, 4)})
    join, bound = weights(B, 0), weights(B, 1)
    assert join[:6].sum() == 0 and join[6] == 16 and comb(6, 2) == 15
    assert (bound[5], bound[6]) == (1, 10) and 2 * 3 + 2 * 2 == 10
    # leading-order crossover 6x = 1 -> p = 1/7; exact crossover near 0.19
    f = lambda p: (lambda P: P[0] - P[1])(class_probs(B, p))
    assert f(0.18) < 0 < f(0.20)


# ---------------------------------------------------------------- day 12
def test_day12():
    assert round(1 / 36, 3) == 0.028
    assert round(1 / (4 * 2.638 ** 2), 3) == 0.036
