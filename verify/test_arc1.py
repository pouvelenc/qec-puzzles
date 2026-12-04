"""Days 1-5: the repetition code."""
from math import comb, exp, log

import numpy as np
import pytest

from verify.codes import all_errors, bits, gf2_rank, prob, repetition, syndrome

H5 = repetition(5)
E5 = all_errors(5)
S5 = syndrome(H5, E5)


def explanations(s: str) -> set[str]:
    return {"".join(map(str, e)) for e in E5[(S5 == bits(s)).all(1)]}


def fail(d: int, p: float) -> float:
    m = (d + 1) // 2
    return sum(comb(d, w) * p**w * (1 - p) ** (d - w) for w in range(m, d + 1))


# ---------------------------------------------------------------- day 1
def test_day01_explanations():
    assert explanations("1001") == {"01110", "10001"}


def test_day01_every_syndrome_two():
    _, counts = np.unique(S5, axis=0, return_counts=True)
    assert len(counts) == 16 and set(counts) == {2}
    assert 2 ** (5 - gf2_rank(H5)) == 2


def test_day01_kernel():
    assert explanations("0000") == {"00000", "11111"}


# ---------------------------------------------------------------- day 2
def test_day02_ratio():
    p = np.full(5, 0.1)
    assert prob(bits("10001"), p) / prob(bits("01110"), p) == pytest.approx(9)


def test_day02_mw_fails_iff_weight_ge3():
    # minimum-weight decoder on every error: wrong iff the true error is the heavier of its pair
    for e in E5:
        partner = e ^ 1
        chosen = e if e.sum() < partner.sum() else partner
        assert (chosen != e).any() == (e.sum() >= 3)


def test_day02_numbers():
    assert 10 * 0.1**3 * 0.9**2 == pytest.approx(0.0081)
    assert fail(5, 0.1) == pytest.approx(0.00856)
    assert 10 * 0.01**3 * 0.99**2 == pytest.approx(9.80e-6, rel=1e-3)
    assert fail(5, 0.01) == pytest.approx(9.85e-6, rel=1e-3)


# ---------------------------------------------------------------- day 3
def test_day03():
    p, q = 0.05, 0.001
    pri = np.array([p, p, q, q, p])
    assert explanations("0101") == {"00110", "11001"}
    ratio = prob(bits("11001"), pri) / prob(bits("00110"), pri)
    assert round(ratio) == 146
    w = lambda x: log((1 - x) / x)
    assert round(w(p), 2) == 2.94 and round(w(q), 2) == 6.91
    assert round(2 * w(q), 2) == 13.81 and round(3 * w(p), 2) == 8.83
    assert round(2 * w(q) - 3 * w(p), 2) == 4.98
    assert exp(2 * w(q) - 3 * w(p)) == pytest.approx(ratio)
    qstar = 1 / (1 + 19**1.5)
    assert round(19**1.5, 1) == 82.8 and round(qstar, 4) == 0.0119
    pri2 = np.array([p, p, qstar, qstar, p])
    assert prob(bits("11001"), pri2) == pytest.approx(prob(bits("00110"), pri2))


# ---------------------------------------------------------------- day 4
def test_day04():
    p = 0.01
    lead = lambda d: comb(d, (d + 1) // 2) / comb(d + 2, (d + 3) // 2) / (p * (1 - p))
    assert round(lead(3)) == 30 and round(lead(5)) == 29
    exact = [fail(d, p) / fail(d + 2, p) for d in (3, 5, 7)]
    assert [round(x, 1) for x in exact] == [30.3, 28.8, 28.0]
    assert round(1 / (4 * p * (1 - p))) == 25
    for m in range(1, 30):
        assert comb(2 * m + 1, m + 1) / comb(2 * m - 1, m) == pytest.approx((2 * m + 1) * 2 * m / ((m + 1) * m))
    # the exact Lambda decreases towards the limit and stays above 1 for p < 1/2
    for p in (0.05, 0.2, 0.3, 0.45):
        lam = [fail(d, p) / fail(d + 2, p) for d in range(3, 60, 2)]
        assert all(a > b > 1 for a, b in zip(lam, lam[1:]))
        assert lam[-1] == pytest.approx(1 / (4 * p * (1 - p)), rel=0.06)
    assert fail(3, 0.5) == pytest.approx(0.5) and fail(9, 0.5) == pytest.approx(0.5)
    # snippet comment values at p = 0.2
    assert [round(fail(d, 0.2), 4) for d in (3, 5, 7)] == [0.104, 0.0579, 0.0333]
    # afterwards: Lambda = 2 at large d
    assert round((1 - 0.5**0.5) / 2, 3) == 0.146


# ---------------------------------------------------------------- day 5
def test_day05():
    # residual of any two explanations of the same syndrome is 00000 or 11111
    for s in np.unique(S5, axis=0):
        ex = E5[(S5 == s).all(1)]
        for a in ex:
            for b in ex:
                assert "".join(map(str, a ^ b)) in {"00000", "11111"}
    # the minimum-weight choice maximises P(correct | s) for uniform p < 1/2
    for p in (0.1, 0.3, 0.45):
        pri = np.full(5, p)
        for s in np.unique(S5, axis=0):
            ex = E5[(S5 == s).all(1)]
            light = ex[np.argmin(ex.sum(1))]
            assert prob(light, pri) == max(prob(e, pri) for e in ex)
