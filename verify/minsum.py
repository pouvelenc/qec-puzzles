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
    t = 0
    for t in range(1, max_iter + 1):
        # check update
        c2v = np.empty(E)
        for i in range(M):
            idx = np.flatnonzero(rows == i)
            vals = v2c[idx]
            neg = np.signbit(vals)
            mags = np.abs(vals)
            for k, e in enumerate(idx):
                others = np.arange(len(idx)) != k
                sign_neg = (neg[others].sum() + s[i]) % 2 == 1
                val = alpha * (mags[others].min() if others.any() else np.finfo(float).max)
                c2v[e] = -val if sign_neg else val
        # bias, variable update, damping
        Lam = lam if g is None else (1 - g) * lam + g * marg
        new = np.empty(E)
        newmarg = Lam.copy()
        for j in range(N):
            idx = np.flatnonzero(cols == j)
            tot = c2v[idx].sum()
            newmarg[j] = Lam[j] + tot
            for e in idx:
                new[e] = Lam[j] + tot - c2v[e]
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
