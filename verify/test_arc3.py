"""Days 13-17: time, detectors, diagonal edges, hyperedges and degeneracy."""
import heapq
import itertools
from math import comb, log

import numpy as np

from verify.codes import (all_errors, class_probs, edge_set, planar_enumerator, repetition_rounds,
                          syndrome, toric, toric_faces)


def weights(A, k):
    W = np.zeros(A.shape[1] + A.shape[2], dtype=np.int64)
    for a in range(A.shape[1]):
        for b in range(A.shape[2]):
            W[a + b] += A[k, a, b]
    return W


# ---------------------------------------------------------------- day 13
def test_day13():
    table = ["0000", "0100", "0000", "0011", "0011"]
    prev, lit = "0000", set()
    for t, row in enumerate(table, start=1):
        lit |= {(t, i) for i in range(4) if row[i] != prev[i]}
        prev = row
    assert lit == {(2, 1), (3, 1), (4, 2), (4, 3)}
    assert repetition_rounds(5, 5, misreads=[(2, 1)], flips=[(4, 3)]) == lit
    assert repetition_rounds(5, 5, misreads=[(5, 2)]) == {(5, 2), (6, 2)}


# ---------------------------------------------------------------- day 14
def test_day14():
    A = planar_enumerator(4, 7, {(1, 1), (4, 3)})
    assert A[0, 2, 3] == 10 and A[0, :2].sum() == 0                 # joining: 2 flips, 3 misreads
    assert A[1, 3, 0] == 1 and A[1, :3].sum() == 0 and A[1, 3, 1] == 6
    wp = log(99)
    assert round(wp / 3, 2) == 1.53
    q_len = 1 / (1 + np.exp(wp / 3))
    assert round(q_len, 2) == 0.18
    xp = 0.01 / 0.99
    xq = (xp / 10) ** (1 / 3)
    assert round(xq / (1 + xq), 2) == 0.09
    ratio = lambda q: (lambda P: P[0] / P[1])(class_probs(A, 0.01, q))
    assert ratio(0.10) < 1 < ratio(0.12)
    # a crossing string has 5 edges; misreads alone never cross
    A0 = planar_enumerator(4, 7, set())
    assert np.flatnonzero(weights(A0, 1))[0] == 5


# ---------------------------------------------------------------- day 15
def shortest(start, goal, diagonals, C=4, R=8):
    """Dijkstra on the spacetime grid (rounds 1..R, checks 0..C-1), with optional diagonals."""
    def nbrs(t, i):
        for dt, di in ((0, 1), (0, -1), (1, 0), (-1, 0)) + (((1, 1), (-1, -1)) if diagonals else ()):
            if 1 <= t + dt <= R and 0 <= i + di < C:
                yield (t + dt, i + di)
    dist, pq = {start: 0}, [(0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == goal:
            return d
        for v in nbrs(*u):
            if d + 1 < dist.get(v, 1e9):
                dist[v] = d + 1
                heapq.heappush(pq, (d + 1, v))


def test_day15():
    for j in (1, 2, 3):
        assert repetition_rounds(5, 6, mid_flips=[(3, j)]) == {(3, j - 1), (4, j)}
    assert repetition_rounds(5, 6, mid_flips=[(3, 0)]) == {(4, 0)}
    assert repetition_rounds(5, 6, mid_flips=[(3, 4)]) == {(3, 3)}
    assert shortest((3, 0), (5, 2), True) == 2 and shortest((3, 0), (5, 2), False) == 4
    assert shortest((3, 2), (5, 0), True) == 4
    # boundary explanations: check i to the left boundary costs i+1, to the right 4-i
    assert (0 + 1) + (4 - 2) == 3 and (4 - 2) + (0 + 1) == 3


# ---------------------------------------------------------------- day 16
def test_day16():
    H = np.array([[1, 0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 1, 0, 1], [0, 0, 1, 0, 1, 1, 1]], dtype=np.uint8)
    cols = {tuple(H[:, j]) for j in range(7)}
    assert len(cols) == 7 and (0, 0, 0) not in cols
    E = all_errors(7)
    S = syndrome(H, E)
    ex = E[(S == 1).all(1)]
    w = ex.sum(1)
    assert (w == 1).sum() == 1 and (w == 2).sum() == 3
    faces_span = {tuple(np.array(c) @ H % 2) for c in itertools.product([0, 1], repeat=3)}
    assert sorted(sum(f) for f in faces_span) == [0, 4, 4, 4, 4, 4, 4, 4]
    residual = np.array([0, 0, 1, 1, 0, 0, 1])           # c, ab, centre
    assert not syndrome(H, residual[None]).any() and tuple(residual) not in faces_span


# ---------------------------------------------------------------- day 17
def test_day17():
    L = 5
    H, F = toric(L).astype(np.int64), toric_faces(L)
    light = [s for s in itertools.combinations(range(2 * L * L), 4) if not (H[:, list(s)].sum(1) % 2).any()]
    assert len(light) == 25
    faces = {tuple(np.flatnonzero(f)) for f in F}
    assert {tuple(s) for s in light} == faces
    assert (F.astype(np.int64) @ H.T % 2 == 0).all()
    t = np.zeros(L * L, dtype=np.uint8); t[[1 * L + 1, 2 * L + 2]] = 1
    two = [s for s in itertools.combinations(range(2 * L * L), 2) if ((H[:, list(s)].sum(1) % 2) == t).all()]
    assert len(two) == 2
