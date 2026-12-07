"""Days 25-31: dynamics and remedies."""
import itertools
import math

import numpy as np
import pytest

from figures.arc5 import DAMPED30, UNDAMPED30, relay_tables
from verify.codes import h_edge, repetition, toric, v_edge
from verify.minsum import minsum
from verify.osd import osd0
from verify.test_arc4 import FACE_H, FACE_S, lengths_by_bit

# the frustrated triangle: columns x0, x1, x2, u0, u1, u2; check c_k = {x_k, x_k+1, u_k}
H3 = np.zeros((3, 6), dtype=np.uint8)
for _k in range(3):
    H3[_k, _k] = H3[_k, (_k + 1) % 3] = H3[_k, 3 + _k] = 1
LAM3 = np.array([1, 1, 1, 5, 5, 5.0])
S3 = np.array([1, 0, 0])


def valid(H, e, s):
    return bool(((np.asarray(H) @ e) % 2 == s).all())


def explanations(H, lam, s):
    """All explanations of s, as (length, bits), lightest first (brute force)."""
    out = []
    for e in itertools.product([0, 1], repeat=H.shape[1]):
        e = np.array(e)
        if valid(H, e, s):
            out.append((float(lam @ e), tuple(np.flatnonzero(e))))
    return sorted(out)


def edge(rows, cols, c, v):
    return int(np.flatnonzero((rows == c) & (cols == v))[0])


# ---------------------------------------------------------------- day 25
def test_day25():
    # one trip (three iterations) maps x = nu(x0 -> c0) to 3 - x: from the prior 1, it goes 2, 1, 2, 1
    r = minsum(H3, LAM3, S3, max_iter=24, stop=False, record=True)
    rows, cols = r["edges"]
    e = edge(rows, cols, 0, 0)
    xs = [1.0] + [h["v2c"][e] for h in r["history"]]
    assert [xs[t] for t in range(0, 25, 3)] == [1, 2, 1, 2, 1, 2, 1, 2, 1]
    assert not any(valid(H3, h["decision"], S3) for h in r["history"])
    # the trip map for general x, |x| < 5, and its damped form
    for x in np.linspace(-4.5, 4.5, 19):
        m = -x                      # c0 is lit
        m = 1 + m                   # x1
        m = 1 + m                   # x2 (c1 passes it on)
        m = 1 + m                   # x0 (c2 passes it on)
        assert m == pytest.approx(3 - x)
        for beta in (0.25, 0.5, 0.75):
            assert (1 - beta) * x + beta * (3 - x) == pytest.approx((1 - 2 * beta) * x + 3 * beta)
    assert 3 - 1.5 == 1.5
    # damped BP reaches the fixed point M = (0, 0, 0, 3.5, 4.5, 4.5), whose decision explains nothing
    rd = minsum(H3, LAM3, S3, max_iter=200, beta=0.5)
    assert not rd["success"]
    assert np.allclose(rd["marginals"], [0, 0, 0, 3.5, 4.5, 4.5])
    assert list(rd["decision"]) == [1, 1, 1, 0, 0, 0] and not valid(H3, rd["decision"], S3)
    # plain and damped BP fail for every beta tried
    for beta in (1, 0.75, 0.5, 0.25):
        assert not minsum(H3, LAM3, S3, max_iter=300, beta=beta)["success"]
    # the lightest explanations: u0 (5), then x0 + u2 and x1 + u1 (6)
    ex = explanations(H3, LAM3, S3)
    assert ex[0] == (5.0, (3,))
    assert sorted(ex[1:3]) == [(6.0, (0, 5)), (6.0, (1, 4))] and ex[3][0] > 6
    # loop bits alone light an even number of loop checks
    for e in itertools.product([0, 1], repeat=3):
        assert (H3[:, :3] @ np.array(e)).sum() % 2 == 0


# ---------------------------------------------------------------- day 26
ROW_H = repetition(9)
ROW_S = np.zeros(8, dtype=int)
ROW_S[3] = 1


def row_fixed_point(j, a):
    left = sum(2 * a ** abs(k - j) for k in range(4))
    right = sum(2 * a ** abs(k - j) for k in range(4, 9))
    return left - right if j <= 3 else right - left


def bisect(f, lo, hi):
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def test_day26():
    # damping keeps the fixed points: the damped run on the row ends where the plain one does
    plain = minsum(ROW_H, np.full(9, 2.0), ROW_S, max_iter=60, stop=False)
    damped = minsum(ROW_H, np.full(9, 2.0), ROW_S, max_iter=200, beta=0.5, stop=False)
    assert np.allclose(plain["marginals"], [-2, -2, -2, -2, 2, 2, 2, 2, 2])
    assert np.allclose(damped["marginals"], plain["marginals"])
    # normalized BP: each bit discounts the others by alpha per step, fixed point after 8 iterations
    for a in (0.75, 0.9, 0.94, 0.95, 0.96, 1.0):
        r = minsum(ROW_H, np.full(9, 2.0), ROW_S, max_iter=12, alpha=a, stop=False, record=True)
        expect = [row_fixed_point(j, a) for j in range(9)]
        assert np.allclose(r["history"][7]["marginals"], expect)          # iteration 8
        assert np.allclose(r["marginals"], expect)
    assert row_fixed_point(0, 1.0) == pytest.approx(-2)
    # the numbers of part 3
    a = 0.75
    side = lambda j, ks: sum(2 * a ** abs(k - j) for k in ks)
    assert round(side(0, range(4)), 2) == 5.47 and round(side(0, range(4, 9)), 2) == 1.93
    assert round(side(3, range(4)), 2) == 5.47 and round(side(3, range(4, 9)), 2) == 4.58
    assert round(side(4, range(4)), 2) == 4.10 and round(side(4, range(4, 9)), 2) == 6.10
    assert round(row_fixed_point(0, a), 2) == 3.54 and round(row_fixed_point(3, a), 2) == 0.89
    assert row_fixed_point(4, a) == pytest.approx(2.0)
    r = minsum(ROW_H, np.full(9, 2.0), ROW_S, max_iter=40, alpha=a)
    assert not r["success"] and not r["decision"].any()
    # BP is right only for alpha above about 0.951, where b0 changes its mind
    thresholds = [bisect(lambda x: row_fixed_point(j, x), 0.5, 0.999999) for j in range(4)]
    assert round(thresholds[0], 3) == 0.951 and round(thresholds[3], 3) == 0.857
    assert max(thresholds) == thresholds[0]
    for a in np.arange(0.90, 1.0001, 0.004):
        r = minsum(ROW_H, np.full(9, 2.0), ROW_S, max_iter=40, alpha=a)
        assert r["success"] == (a > thresholds[0]), a
    # on the triangle, alpha < 1 makes the trip slope -alpha^3: BP settles, on flipping nothing
    for a in (0.75, 0.9):
        r = minsum(H3, LAM3, S3, max_iter=300, alpha=a, stop=False, record=True)
        tail = np.array([h["marginals"] for h in r["history"][-6:]])
        assert np.ptp(tail, axis=0).max() < 1e-6
        assert not r["decision"].any()
        x = 0.3
        m = 1 + a * (1 + a * (1 + a * -x))        # one trip: c0 flips, every check scales by alpha
        assert m - (1 + a + a * a) == pytest.approx(-a ** 3 * x)


# ---------------------------------------------------------------- day 27
TRIANGLE_MEMORY = {0.05: 8, 0.1: 5, 0.15: 5, 0.2: 8, 0.25: 8, 0.3: 5, 0.35: 5, 0.4: 5, 0.45: 5,
                   0.5: 8, 0.55: 8, 0.6: 8, 0.65: 8, 0.7: 8, 0.75: 5, 0.8: 5, 0.85: 5, 0.9: 5, 0.95: 5}


def test_day27():
    # the threshold for u0, if its evidence stayed at -1.5
    assert 5 - 1.5 / (1 - 0.7) == pytest.approx(0)
    assert 5 - 1.5 / (1 - 0.69) > 0 > 5 - 1.5 / (1 - 0.71)
    for g, length in TRIANGLE_MEMORY.items():
        r = minsum(H3, LAM3, S3, max_iter=300, gamma=g)
        assert r["success"], g
        assert LAM3 @ r["decision"] == length, g
        if length == 5:
            assert list(r["decision"]) == [0, 0, 0, 1, 0, 0]
        else:
            assert list(r["decision"]) == [1, 1, 1, 1, 0, 0]
        if g >= 0.75:
            assert r["iterations"] == 3
    # the bias is the prior plus fading past evidence
    g = 0.3
    r = minsum(H3, LAM3, S3, max_iter=20, gamma=g, stop=False, record=True)
    Ms = [LAM3] + [h["marginals"] for h in r["history"]]
    bias = [None] + [(1 - g) * LAM3 + g * Ms[t - 1] for t in range(1, len(Ms))]
    S = [None] + [Ms[t] - bias[t] for t in range(1, len(Ms))]
    for t in range(1, len(Ms)):
        unrolled = LAM3 + sum(g ** k * S[t - k] for k in range(1, t))
        assert np.allclose(bias[t], unrolled)


# ---------------------------------------------------------------- day 28
def test_day28():
    M = np.array([0, 0, 0, 3.5, 4.5, 4.5])
    decision, kept = osd0(H3, [1, 0, 0], M)
    assert kept == [0, 1, 3] and list(decision) == [0, 0, 0, 1, 0, 0]
    assert ((H3[:, 0] + H3[:, 1]) % 2 == H3[:, 2]).all()          # x2 = x0 + x1
    decision, kept = osd0(H3, [0, 1, 1], M)
    assert kept == [0, 1, 3] and list(decision) == [1, 1, 0, 0, 0, 0]
    assert list(H3[:, 2]) == [0, 1, 1]                             # x2 alone explains 011
    lam = np.array([1, 1, 1, 5, 5, 5.0])
    assert explanations(H3, lam, np.array([0, 1, 1]))[0] == (1.0, (2,))
    # OSD-0 never keeps every column of an invisible error: the kept columns are independent
    rng = np.random.default_rng(0)
    for _ in range(50):
        decision, kept = osd0(H3, rng.integers(0, 2, 3), rng.normal(size=6))
        assert len(kept) == 3 and not {0, 1, 2} <= set(kept)


# ---------------------------------------------------------------- day 29
def test_day29():
    data = relay_tables()
    wins = [w for _, w in data]
    assert len(data) == 200
    assert wins.count("A") == 95 and wins.count("B") == 103 and wins.count("fail") == 2
    decided = [(d, w) for d, w in data if w in "AB"]
    assert sum((d > 0) == (w == "A") for d, w in decided) == 192
    assert all(abs(d) < 1.4 for d, _ in data)                      # inside the figure
    # at day 21's fixed point, S = -lambda, so M = -gamma / (1 - gamma) lambda
    for g in (-0.2, 0.1, 0.5):
        assert 2 + (-2) / (1 - g) == pytest.approx(-g / (1 - g) * 2)


# ---------------------------------------------------------------- day 30
def face_iterations(eps, beta):
    lam = np.array([2 - eps, 2, 2, 2])
    return minsum(FACE_H, lam, FACE_S, max_iter=40000, beta=beta)["iterations"]


def test_day30():
    ks = range(1, 13)
    assert [face_iterations(2.0 ** -k, 1.0) for k in ks] == UNDAMPED30 == [4 * 2 ** k for k in ks]
    assert [face_iterations(2.0 ** -k, 0.3) for k in ks] == DAMPED30
    assert min(DAMPED30) == 3 and max(DAMPED30) == 26
    assert all(face_iterations(2.0 ** -k, 0.5) == 2 for k in ks)
    # the damped map shrinks the distance to (2, 0) by sqrt((1 - b)^2 + b^2)
    rng = np.random.default_rng(1)
    for beta in (0.3, 0.5, 0.7):
        rho = math.hypot(1 - beta, beta)
        for _ in range(5):
            a, b = rng.normal(size=2) * 3
            a2, b2 = (1 - beta) * a + beta * (2 + b), (1 - beta) * b + beta * (2 - a)
            assert math.hypot(a2 - 2, b2) == pytest.approx(rho * math.hypot(a - 2, b))
    assert round(math.hypot(0.5, 0.5), 2) == 0.71 and round(math.hypot(0.7, 0.3), 2) == 0.76
    assert round(math.log(2) / math.log(1 / math.hypot(0.7, 0.3)), 1) == 2.5
    # one damped step from (2, 2) lands on (3, 1), where M = 0; then the nudge decides the signs
    assert (0.5 * 2 + 0.5 * (2 + 2), 0.5 * 2 + 0.5 * (2 - 2)) == (3.0, 1.0)
    for eps in (0, 0.25, 2.0 ** -6, 2.0 ** -12):
        r = minsum(FACE_H, np.array([2 - eps, 2, 2, 2]), FACE_S, max_iter=2, beta=0.5, stop=False, record=True)
        assert np.allclose(r["history"][0]["marginals"], [2 - eps, 2 - eps, 2, 2 + eps])
        assert np.allclose(r["history"][1]["marginals"], [-eps, -eps, eps, eps])
    # a uniform spread of gaps: P(T > t) = 4/t
    assert 4 / 100 == 0.04 and 4 / 1000 == 0.004


# ---------------------------------------------------------------- day 31
L = 5
TORUS = toric(L)
LAM_T = np.full(2 * L * L, math.log(9.0))
VARIANTS = ({}, {"beta": 0.5}, {"alpha": 0.75}, {"gamma": 0.2})


def lit(*checks):
    s = np.zeros(L * L, dtype=int)
    for r, c in checks:
        s[r * L + c] = 1
    return s


def symmetry(vmap):
    """The bit permutation of a vertex map of the torus (which must map edges to edges)."""
    perm = np.zeros(2 * L * L, dtype=int)
    for r in range(L):
        for c in range(L):
            for j, (a, b) in ((h_edge(L, r, c), ((r, c), (r, c + 1))), (v_edge(L, r, c), ((r, c), (r + 1, c)))):
                (ra, ca), (rb, cb) = vmap(*a), vmap(*b)
                ra, ca, rb, cb = ra % L, ca % L, rb % L, cb % L
                if ra == rb:
                    perm[j] = h_edge(L, ra, ca) if (cb - ca) % L == 1 else h_edge(L, rb, cb)
                else:
                    perm[j] = v_edge(L, ra, ca) if (rb - ra) % L == 1 else v_edge(L, rb, cb)
    return perm


def check_perm(vmap):
    return np.array([(vmap(r, c)[0] % L) * L + vmap(r, c)[1] % L for r in range(L) for c in range(L)])


ANTI = lambda r, c: (3 - c, 3 - r)
DIAG = lambda r, c: (c, r)
MIRROR = lambda r, c: (r, 4 - c)
HALF = lambda r, c: (3 - r, 4 - c)


def is_symmetry(vmap, s):
    perm, cperm = symmetry(vmap), check_perm(vmap)
    P = np.zeros((2 * L * L,) * 2, dtype=int)
    P[perm, np.arange(2 * L * L)] = 1
    C = np.zeros((L * L,) * 2, dtype=int)
    C[cperm, np.arange(L * L)] = 1
    return (C @ TORUS @ P.T == TORUS).all() and (s[cperm] == s).all()


def check_edges(r, c):
    return [h_edge(L, r, c), h_edge(L, r, c - 1), v_edge(L, r, c), v_edge(L, r - 1, c)]


def test_day31_rule():
    # (a) anti-transpose, (c) main diagonal: fix a lit check, move all its edges -> BP fails, symmetrically
    for vmap, s, fixed in ((ANTI, lit((1, 2), (2, 1)), (1, 2)),
                           (DIAG, lit((1, 1), (1, 2), (2, 1), (2, 2)), (1, 1))):
        perm = symmetry(vmap)
        assert is_symmetry(vmap, s) and (perm[perm] == np.arange(2 * L * L)).all()
        assert tuple(x % L for x in vmap(*fixed)) == fixed
        assert all(perm[j] != j for j in check_edges(*fixed))
        for kw in VARIANTS:
            r = minsum(TORUS, LAM_T, s, max_iter=300, record=True, **kw)
            assert not r["success"], kw
            assert all(np.array_equal(h["marginals"][perm], h["marginals"]) for h in r["history"])
    # (b): the mirror swaps the lit checks; the straight path is symmetric and BP finds it in 2
    s = lit((1, 1), (1, 3))
    assert is_symmetry(MIRROR, s) and check_perm(MIRROR)[1 * L + 1] == 1 * L + 3
    path = [h_edge(L, 1, 1), h_edge(L, 1, 2)]
    assert sorted(symmetry(MIRROR)[path]) == sorted(path)
    r = minsum(TORUS, LAM_T, s, max_iter=300)
    assert r["success"] and r["iterations"] == 2 and sorted(np.flatnonzero(r["decision"])) == sorted(path)
    assert all(minsum(TORUS, LAM_T, s, max_iter=300, **kw)["success"] for kw in VARIANTS)


def test_day31_tie():
    s = lit((1, 1), (2, 3))
    N = 2 * L * L
    sols = []
    for w in (1, 2, 3):
        for c in itertools.combinations(range(N), w):
            e = np.zeros(N, dtype=int)
            e[list(c)] = 1
            if valid(TORUS, e, s):
                sols.append(set(c))
        if sols:
            break
    rrd = {h_edge(L, 1, 1), h_edge(L, 1, 2), v_edge(L, 1, 3)}
    rdr = {h_edge(L, 1, 1), v_edge(L, 1, 2), h_edge(L, 2, 2)}
    drr = {v_edge(L, 1, 1), h_edge(L, 2, 1), h_edge(L, 2, 2)}
    assert w == 3 and sorted(map(sorted, sols)) == sorted(map(sorted, [rrd, rdr, drr]))
    union = rrd | rdr | drr
    assert len(union) == 7 and all(0 < sum(j in p for p in sols) < 3 for j in union)
    assert rdr - rrd - drr == {v_edge(L, 1, 2)}
    # the half turn keeps the syndrome, keeps exactly two edges, and keeps right-down-right
    perm = symmetry(HALF)
    assert is_symmetry(HALF, s) and check_perm(HALF)[1 * L + 1] == 2 * L + 3
    assert set(np.flatnonzero(perm == np.arange(N))) == {v_edge(L, 1, 2), h_edge(L, 4, 4)}
    assert set(perm[list(rdr)]) == rdr
    # BP fails in every variant; damped BP settles with M = 0 on all seven edges
    for kw in VARIANTS:
        assert not minsum(TORUS, LAM_T, s, max_iter=300, **kw)["success"], kw
    rd = minsum(TORUS, LAM_T, s, max_iter=300, beta=0.5, stop=False)
    assert np.allclose(rd["marginals"][sorted(union)], 0)


def test_day31_bplab_rounding():
    """bplab adds messages in check order; the anti-transpose reverses it, so rounding breaks the tie."""
    bplab = pytest.importorskip("bplab")
    problem = bplab.DecodingProblem(TORUS, np.full(2 * L * L, 0.1), np.zeros((1, 2 * L * L), dtype=np.uint8))
    perm = symmetry(ANTI)
    for s, kw, expect in ((lit((1, 2), (2, 1)), {"relax": 0.5}, 2),
                          (lit((1, 2), (2, 1)), {"relax": 0.3}, 133),
                          (lit((1, 2), (2, 1)), {"gamma": 0.2}, 154),
                          (lit((1, 2), (2, 1)), {}, None),
                          (lit((1, 2), (2, 1)), {"alpha": 0.75}, None)):
        rec = []
        hook = lambda t, rows, state, decision, converged: rec.append(np.array(state.marginals[0], dtype=float))
        r = bplab.MinSumBP(problem, max_iter=300, **kw).decode(s.astype(np.uint8), hooks=[hook])
        assert bool(r.success[0]) == (expect is not None), kw
        if expect is not None:
            assert int(r.iterations[0]) == expect
        gap = max(np.abs(m[perm] - m).max() for m in rec[:2])
        assert 0 < gap < 1e-14
    # the main diagonal keeps the order of the checks, and bplab fails there too
    s = lit((1, 1), (1, 2), (2, 1), (2, 2))
    for kw in ({}, {"relax": 0.5}, {"alpha": 0.75}, {"gamma": 0.2}):
        assert not bplab.MinSumBP(problem, max_iter=300, **kw).decode(s.astype(np.uint8)).success[0]
