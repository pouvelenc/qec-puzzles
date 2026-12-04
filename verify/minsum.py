"""A small reference min-sum decoder with bplab's conventions, for checking puzzle claims.

Conventions (as in bplab, src/bplab/maps.py):
  lambda_j = log((1 - p_j) / p_j); positive means "probably not flipped".
  check:    mu_{i->j} = alpha (-1)^s_i  prod_{j' != j} sgn nu_{j'->i}  min_{j' != j} |nu_{j'->i}|
            (the sign is the sign bit, so -0.0 counts as negative)
  memory:   Lambda_j = (1 - gamma_j) lambda_j + gamma_j M_j(t-1)   (M(0) = lambda with memory)
  variable: nu_{j->i} = Lambda_j + sum_{i' != i} mu_{i'->j},   M_j = Lambda_j + sum_i mu_{i->j}
  damping:  nu <- (1 - beta) nu_old + beta nu_new   (messages only)
  decision: e_j = 1 iff M_j <= 0; stop as soon as H e = s.
"""
from __future__ import annotations

import numpy as np


def llr(priors):
    priors = np.asarray(priors, dtype=float)
    return np.log((1 - priors) / priors)


def minsum(H, lam, syndrome, max_iter=100, alpha=1.0, gamma=None, beta=1.0, marginals0=None,
           stop=True, record=False):
    H = np.asarray(H, dtype=np.uint8)
    lam = np.asarray(lam, dtype=float)
    s = np.asarray(syndrome, dtype=np.uint8)
    M, N = H.shape
    rows, cols = np.nonzero(H)                          # edges (check, variable)
    E = len(rows)
    v2c = lam[cols].copy()
    if marginals0 is not None:
        marg = np.array(marginals0, dtype=float)
    elif gamma is not None:
        marg = lam.copy()
    else:
        marg = np.zeros(N)
    g = None if gamma is None else np.broadcast_to(np.asarray(gamma, dtype=float), (N,))
    history = []
    dec = (marg <= 0).astype(np.uint8)
    # edges grouped by check, padded to the largest check degree
    deg = np.bincount(rows, minlength=M)
    dc = int(deg.max())
    slots = np.full((M, dc), -1)
    for i in range(M):
        e = np.flatnonzero(rows == i)
        slots[i, :len(e)] = e
    pad = slots < 0
    flat = slots[~pad]                                  # edge ids in slot order (= edge order)
    big = np.finfo(float).max
    t = 0
    for t in range(1, max_iter + 1):
        # check update: sign from the others' sign bits, size from the smallest other size
        vals = np.where(pad, big, v2c[np.where(pad, 0, slots)])
        neg = np.signbit(vals) & ~pad
        mags = np.abs(vals)
        parity = (neg.sum(1) + s) % 2 == 1
        out_neg = parity[:, None] ^ neg
        min1 = mags.min(1, keepdims=True)
        is_min = mags == min1
        unique = is_min & (is_min.sum(1, keepdims=True) == 1)
        min2 = np.where(is_min, big, mags).min(1, keepdims=True)
        val = alpha * np.where(unique, min2, min1)
        c2v = np.empty(E)
        c2v[flat] = np.where(out_neg, -val, val)[~pad]
        # bias, variable update
        Lam = lam if g is None else (1 - g) * lam + g * marg
        tot = np.bincount(cols, weights=c2v, minlength=N)   # sequential sums, in edge order
        newmarg = Lam + tot
        new = Lam[cols] + tot[cols] - c2v
        v2c = (1 - beta) * v2c + beta * new if beta != 1.0 else new
        marg = newmarg
        dec = (marg <= 0).astype(np.uint8)
        if record:
            history.append({"c2v": c2v.copy(), "v2c": v2c.copy(), "marginals": marg.copy(), "decision": dec.copy()})
        if stop and ((H.astype(int) @ dec) % 2 == s).all():
            return {"decision": dec, "marginals": marg, "iterations": t, "success": True,
                    "history": history, "edges": (rows, cols)}
    ok = bool(((H.astype(int) @ dec) % 2 == s).all())
    return {"decision": dec, "marginals": marg, "iterations": t, "success": ok,
            "history": history, "edges": (rows, cols)}
