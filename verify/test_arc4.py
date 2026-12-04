"""Days 18-24: belief propagation by hand."""
import itertools

import numpy as np

from verify.codes import repetition, toric
from verify.minsum import minsum


def lengths_by_bit(H, lam, s):
    """For each bit: (lightest explanation flipping it) - (lightest not flipping it), by brute force."""
    H = np.asarray(H)
    N = H.shape[1]
    best = [[np.inf, np.inf] for _ in range(N)]
    for e in itertools.product([0, 1], repeat=N):
        e = np.array(e)
        if ((H @ e) % 2 == s).all():
            w = float(lam @ e)
            for j in range(N):
                best[j][e[j]] = min(best[j][e[j]], w)
    return np.array([b[1] - b[0] for b in best])


def check_message(nu, s, j):
    """Day 18's definition: shortest with b_j flipped minus shortest with b_j not flipped."""
    others = [k for k in range(len(nu)) if k != j]
    best = {0: np.inf, 1: np.inf}
    for x in itertools.product([0, 1], repeat=len(others)):
        cost = sum(nu[k] for k, xk in zip(others, x) if xk)
        for xj in (0, 1):
            if (sum(x) + xj) % 2 == s:
                best[xj] = min(best[xj], cost)
    return best[1] - best[0]


def check_rule(nu, s, j):
    others = [nu[k] for k in range(len(nu)) if k != j]
    sign = (-1) ** s * np.prod([1 if v > 0 else -1 for v in others])
    return sign * min(abs(v) for v in others)


# ---------------------------------------------------------------- day 18
def test_day18():
    for nu, expect in (([2.0, 0.5, 3.0, 1.0], [-0.5, -1.0, -0.5, -0.5]),
                       ([2.0, 0.5, -3.0, 1.0], [0.5, 1.0, -0.5, 0.5])):
        by_cost = [check_message(nu, 1, j) for j in range(4)]
        by_rule = [check_rule(nu, 1, j) for j in range(4)]
        assert np.allclose(by_cost, expect) and np.allclose(by_rule, expect)
        r = minsum(np.ones((1, 4)), np.array(nu), np.array([1]), max_iter=1)
        assert np.allclose(r["marginals"] - np.array(nu), expect)
    # the definition and the rule agree in general, and at most two sizes leave a check
    rng = np.random.default_rng(0)
    for _ in range(200):
        nu = list(rng.normal(0, 2, 4).round(2))
        s = int(rng.integers(2))
        msgs = [check_message(nu, s, j) for j in range(4)]
        assert np.allclose(msgs, [check_rule(nu, s, j) for j in range(4)])
        assert len({abs(round(m, 9)) for m in msgs}) <= 2


# ---------------------------------------------------------------- day 19
def test_day19():
    H = repetition(3)
    lam = np.array([1.5, 2.5, 2.0])
    s = np.array([1, 0])
    r = minsum(H, lam, s, max_iter=2, stop=False, record=True)
    m1, m2 = r["history"][0]["marginals"], r["history"][1]["marginals"]
    assert np.allclose(m1, [-1.0, 3.0, 4.5]) and list(r["history"][0]["decision"]) == [1, 0, 0]
    assert np.allclose(m2, [-3.0, 3.0, 3.0])
    assert np.allclose(lengths_by_bit(H, lam, s), m2)
    # iteration 2 messages: edges in (check, bit) order (0,0) (0,1) (1,1) (1,2)
    assert np.allclose(r["history"][1]["c2v"], [-4.5, -1.5, 2.0, 1.0])
    # the echo: each bit sends its whole marginal
    lam2 = np.array([1.0, 3.0])
    send = lam2.copy()
    rows = []
    for _ in range(4):
        to0, to1 = send[1], send[0]                  # unlit check passes on the other number
        M = lam2 + np.array([to0, to1])
        rows.append((to0, to1, *M))
        send = M
    assert rows == [(3, 1, 4, 4), (4, 4, 5, 7), (7, 5, 8, 8), (8, 8, 9, 11)]
    # with extrinsic messages the marginals stay at (4, 4), the exact answer
    r = minsum(np.ones((1, 2)), lam2, np.array([0]), max_iter=6, stop=False, record=True)
    assert all(np.allclose(h["marginals"], [4, 4]) for h in r["history"])
    assert np.allclose(lengths_by_bit(np.ones((1, 2)), lam2, np.array([0])), [4, 4])


# ---------------------------------------------------------------- day 20
def test_day20():
    H = repetition(9)
    lam = np.full(9, 2.0)
    s = np.zeros(8, dtype=int); s[3] = 1
    r = minsum(H, lam, s, max_iter=12, stop=False, record=True)
    M0 = [h["marginals"][0] for h in r["history"]]
    assert np.allclose(M0[:8], [4, 6, 8, 6, 4, 2, 0, -2]) and np.allclose(M0[8:], -2)
    assert np.allclose(lengths_by_bit(H, lam, s)[0], -2)
    # M0 after t iterations is the exact difference for the row cut off after b_t
    for t in range(1, 9):
        cut = lengths_by_bit(repetition(t + 1), lam[:t + 1], s[:t])[0]
        assert np.isclose(M0[t - 1], cut)
    # every marginal is final from iteration max(j, 8 - j) on
    final = r["history"][-1]["marginals"]
    for j in range(9):
        for t in range(max(j, 8 - j), 13):
            assert np.allclose(r["history"][t - 1]["marginals"][j], final[j])
    # with the M <= 0 rule the decision first explains the syndrome at iteration 7
    assert minsum(H, lam, s, max_iter=20)["iterations"] == 7


# ---------------------------------------------------------------- day 21
FACE_H = np.array([[1, 0, 0, 1], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
FACE_S = np.array([1, 0, 1, 0])


def test_day21():
    lam = np.full(4, 2.0)
    assert np.allclose(lengths_by_bit(FACE_H, lam, FACE_S), 0)
    a, b, orbit, Ms = 2.0, 2.0, [], []
    for _ in range(8):
        orbit.append((a, b)); Ms.append(2 - a + b)
        a, b = 2 + b, 2 - a
    assert orbit[:4] == [(2, 2), (4, 0), (2, -2), (0, 0)] and orbit[4] == (2, 2)
    r = minsum(FACE_H, lam, FACE_S, max_iter=8, stop=False, record=True)
    for t, h in enumerate(r["history"]):
        assert np.allclose(h["marginals"], Ms[t])
        assert list(h["decision"]) == ([0] * 4 if Ms[t] > 0 else [1] * 4)
        assert not ((FACE_H @ h["decision"]) % 2 == FACE_S).all()
    # the fixed point (2, 0) has M = 0; damping goes there and still fails
    rd = minsum(FACE_H, lam, FACE_S, max_iter=200, beta=0.5)
    assert not rd["success"] and np.allclose(rd["marginals"], 0, atol=1e-9)


# ---------------------------------------------------------------- day 22
def test_day22():
    L = 5
    H = toric(L)
    N = 2 * L * L
    mirror = np.array([2 * (c * L + r) + 1 - k for r in range(L) for c in range(L) for k in (0, 1)])
    # the reflection is a symmetry of the Tanner graph that fixes the syndrome
    vperm = np.array([c * L + r for r in range(L) for c in range(L)])
    assert (H[vperm][:, mirror] == H).all()
    s = np.zeros(L * L, dtype=int); s[[1 * L + 1, 2 * L + 2]] = 1
    assert (s[vperm] == s).all()
    A = {2 * (1 * L + 1), 2 * (1 * L + 2) + 1}              # right from (1,1), down from (1,2)
    B = {2 * (1 * L + 1) + 1, 2 * (2 * L + 1)}              # down from (1,1), right from (2,1)
    assert {int(mirror[e]) for e in A} == B
    # no edge is fixed, and at each diagonal check the edges form mirror pairs
    assert (mirror != np.arange(N)).all()
    for k in range(L):
        edges = set(np.flatnonzero(H[k * L + k]))
        assert {int(mirror[e]) for e in edges} == edges
    lam = np.full(N, np.log(9.0))
    for kw in ({}, {"beta": 0.5}, {"alpha": 0.75}, {"gamma": 0.3}, {"gamma": -0.2}):
        r = minsum(H, lam, s, max_iter=300, stop=False, record=True, **kw)
        assert all((h["decision"] == h["decision"][mirror]).all() for h in r["history"])
        assert not any(((H @ h["decision"]) % 2 == s).all() for h in r["history"])


# ---------------------------------------------------------------- day 23
def test_day23():
    rng = np.random.default_rng(2)
    for _ in range(5):                                  # the trip map is a shift by l0 + l1 - l2 - l3
        lam = rng.uniform(1, 3, 4)
        shift = lam[0] + lam[1] - lam[2] - lam[3]
        r = minsum(FACE_H, lam, FACE_S, max_iter=24, stop=False, record=True)
        rows, cols = r["edges"]
        e0v0 = int(np.flatnonzero((rows == 0) & (cols == 0))[0])
        e0v1 = int(np.flatnonzero((rows == 1) & (cols == 0))[0])
        for k in (e0v0, e0v1):
            x = [h["v2c"][k] for h in r["history"]]
            assert np.allclose([x[t + 4] - x[t] for t in range(16)], shift)
    lam = np.array([1.75, 2, 2, 2])
    r = minsum(FACE_H, lam, FACE_S, max_iter=20, stop=False, record=True)
    from figures.arc4 import E0_NUDGED
    assert np.allclose([h["marginals"][0] for h in r["history"]], E0_NUDGED)
    m = np.array([h["marginals"] for h in r["history"]])
    assert np.allclose(m[4:, :2] - m[:-4, :2], -0.5) and np.allclose(m[4:, 2:] - m[:-4, 2:], 0.5)
    valid = [((FACE_H @ h["decision"]) % 2 == FACE_S).all() for h in r["history"]]
    assert valid.index(True) == 15 and all(valid[15:])
    assert list(r["history"][15]["decision"]) == [1, 1, 0, 0]
    its = {}
    for k in range(1, 7):
        eps = 2.0 ** -k
        out = minsum(FACE_H, np.array([2 - eps, 2, 2, 2]), FACE_S, max_iter=1000)
        assert out["success"] and list(out["decision"]) == [1, 1, 0, 0]
        its[eps] = out["iterations"]
    assert all(it == round(4 / eps) for eps, it in its.items())          # exactly 4 / eps


# ---------------------------------------------------------------- day 24
def test_day24():
    L = 5
    H = toric(L)
    N = 2 * L * L
    base = np.log(9.0)
    s = np.zeros(L * L, dtype=int); s[[1 * L + 1, 2 * L + 2]] = 1
    A = [2 * (1 * L + 1), 2 * (1 * L + 2) + 1]          # right from (1,1), down from (1,2)
    B = [2 * (1 * L + 1) + 1, 2 * (2 * L + 1)]          # down from (1,1), right from (2,1)
    face = A + B
    # at the corners, off-face messages are positive and larger than both face messages
    ref = minsum(H, np.full(N, base), s, max_iter=300, stop=False, record=True)
    rows, cols = ref["edges"]
    for h in ref["history"]:
        for corner in (1 * L + 1, 1 * L + 2, 2 * L + 1, 2 * L + 2):
            idx = np.flatnonzero(rows == corner)
            fm = [abs(h["v2c"][k]) for k in idx if cols[k] in face]
            om = [h["v2c"][k] for k in idx if cols[k] not in face]
            assert min(om) > 0 and min(abs(x) for x in om) >= max(fm)
    # the face marginals swing as on day 21
    assert all(np.allclose(np.abs(h["marginals"][face]), base) for h in ref["history"])
    for d in (0.25, 0.5, 1.0):
        for sign in (-1, 1):
            for e in range(N):
                lam = np.full(N, base); lam[e] += sign * d
                r = minsum(H, lam, s, max_iter=300)
                if e not in face:
                    assert not r["success"]
                    continue
                assert r["success"]
                win = A if (e in A) == (sign < 0) else B
                assert sorted(np.flatnonzero(r["decision"])) == sorted(win)
                if d == 0.5:
                    assert r["iterations"] == (9 if sign < 0 else 10)
    # raising an off-face prior never changes a face marginal; lowering one reaches it for 20 edges
    reach = {1: 0, -1: 0}
    for sign in (1, -1):
        for e in range(N):
            if e in face:
                continue
            lam = np.full(N, base); lam[e] += sign * 0.5
            r = minsum(H, lam, s, max_iter=60, stop=False, record=True)
            hit = any(np.abs(a["marginals"][face] - b["marginals"][face]).max() > 1e-12
                      for a, b in zip(r["history"], ref["history"]))
            reach[sign] += hit
    assert reach == {1: 0, -1: 20}
