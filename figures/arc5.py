"""Figures for arc 5: dynamics and remedies."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .arc2 import path_edges, torus
from .arc4 import MINUS
from .svg import Fig, Plot


def signed(v):
    return (MINUS + f"{-v:g}") if v < 0 else f"{v:g}"


# ---------------------------------------------------------------- day 25: the frustrated triangle
TRI_X = {0: (165, 40), 1: (262, 196), 2: (68, 196)}
CENTRE = (165, 144)


def _triangle_graph(f: Fig, lit_cls="chk lit"):
    pos_c, pos_u = {}, {}
    for k in range(3):
        (x1, y1), (x2, y2) = TRI_X[k], TRI_X[(k + 1) % 3]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = cx - CENTRE[0], cy - CENTRE[1]
        n = math.hypot(dx, dy)
        pos_c[k] = (cx, cy)
        pos_u[k] = (cx + 58 * dx / n, cy + 58 * dy / n)
    for k in range(3):
        (x1, y1), (x2, y2) = TRI_X[k], TRI_X[(k + 1) % 3]
        f.line(x1, y1, x2, y2, "st")
        f.line(*pos_c[k], *pos_u[k], "st")
    for k in range(3):
        f.square(*pos_c[k], 17, lit_cls if k == 0 else "chk")
        cx, cy = pos_c[k]
        ox, oy = {0: (-20, 14), 1: (0, -16), 2: (20, 14)}[k]
        f.sym(cx + ox, cy + oy, "c", str(k), "lbl")
    for k, (x, y) in TRI_X.items():
        f.circle(x, y, 13, "bit")
        f.text(x, y + 5, "1", "txt small")
        ox, oy = {0: (0, -20), 1: (22, 18), 2: (-22, 18)}[k]
        f.sym(x + ox, y + oy, "x", str(k), "lbl")
    for k, (x, y) in pos_u.items():
        f.circle(x, y, 13, "bit")
        f.text(x, y + 5, "5", "txt small")
        ox, oy = {0: (24, -8), 1: (24, 6), 2: (-24, -8)}[k]
        f.sym(x + ox, y + oy, "u", str(k), "lbl")


def day25_triangle() -> str:
    f = Fig(330, 270, "A triangle of three loop bits x0, x1, x2 with prior 1, and three checks c0, c1, "
                      "c2 between them. Each check also watches one outside bit u0, u1 or u2, with prior 5. "
                      "Check c0 is unsatisfied.")
    _triangle_graph(f)
    return f.svg()


def day25_cobweb() -> str:
    f = Fig(300, 280, "The return map f(x) = 3 minus x, with the diagonal. Starting from x = 1, the cobweb "
                      "path (coloured) goes to 2, back to 1, and so on, circling the fixed point 1.5.")
    P = Plot(f, 44, 24, 220, 200, (0, 3), (0, 3))
    P.axes([0, 1, 1.5, 2, 3], [0, 1, 1.5, 2, 3], xlabel="x", ylabel="f(x)", italic=True, xfmt=lambda v: f"{v:g}",
           yfmt=lambda v: f"{v:g}")
    f.line(P.X(0), P.Y(0), P.X(3), P.Y(3), "grey", dash=True)
    P.curve([0, 3], [3, 0], "ink")
    P.curve([1, 1, 2, 2, 1], [1, 2, 2, 1, 1], "acc")
    for (x0, y0, x1, y1) in ((1, 1, 1, 1.55), (1, 2, 1.55, 2), (2, 2, 2, 1.45), (2, 1, 1.45, 1)):
        f.arrow(P.X(x0), P.Y(y0), P.X(x1), P.Y(y1), "acc", head=7)
    P.point(1.5, 1.5, "dot", r=4)
    return f.svg()


# ---------------------------------------------------------------- day 26: discounted weights
def day26_discount() -> str:
    a = 0.75
    f = Fig(330, 190, "Bar heights: the weight 2 of each bit, discounted by 0.75 per step of distance from "
                      "b0. The four bits of the left consistent error add up to 5.47, the five of the right "
                      "one (coloured) to only 1.93.")
    x0, step, base, scale = 22, 36, 120, 38
    for k in range(9):
        h = 2 * a ** k
        x = x0 + k * step
        f.rect(x - 11, base - h * scale, 22, h * scale, "dot" if k < 4 else "acc-fill")
        f.text(x, base - h * scale - 6, f"{h:.2f}", "lbl small")
        f.sym(x, base + 20, "b", str(k), "lbl")
    f.line(x0 - 16, base, x0 + 8 * step + 16, base, "axis")
    f.square(x0 + 3.5 * step, base + 15, 9, "chk lit-ink")
    f.text(x0 + 1.5 * step, base + 50, "left: 5.47", "txt", italic=False)
    f.text(x0 + 6 * step, base + 50, "right: 1.93", "txt")
    return f.svg()


# ---------------------------------------------------------------- day 27: the memory threshold
def day27_threshold() -> str:
    f = Fig(330, 240, "The fixed-point marginal of u0, 5 minus 1.5 divided by (1 minus gamma), against the "
                      "memory strength gamma. It is negative for gamma above 0.7.")
    P = Plot(f, 44, 24, 260, 170, (-0.5, 0.85), (-6, 5))
    P.axes([-0.5, 0, 0.5, 0.7], [-4, -2, 0, 2, 4], xlabel="γ", ylabel="fixed-point marginal",
           xfmt=signed, yfmt=signed)
    f.line(P.X(-0.5), P.Y(0), P.X(0.85), P.Y(0), "grey", dash=True)
    gs = np.linspace(-0.5, 0.85, 80)
    P.curve(gs, 5 - 1.5 / (1 - gs), "ink")
    P.point(0.7, 0, "acc-fill", r=5)
    return f.svg()


# ---------------------------------------------------------------- day 29: random memory on the torus
@lru_cache(maxsize=1)
def relay_tables(n=200, seed=7):
    """Memory BP with random per-bit strengths on day 22's syndrome: (gamma_A - gamma_B, winner) per table."""
    from verify.codes import toric
    from verify.minsum import minsum
    L = 5
    H = toric(L)
    N = 2 * L * L
    s = np.zeros(L * L, dtype=int); s[[1 * L + 1, 2 * L + 2]] = 1
    A = [2 * (1 * L + 1), 2 * (1 * L + 2) + 1]
    B = [2 * (1 * L + 1) + 1, 2 * (2 * L + 1)]
    lam = np.full(N, math.log(9.0))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        g = rng.uniform(-0.24, 0.66, N)
        r = minsum(H, lam, s, max_iter=200, gamma=g)
        d = sorted(np.flatnonzero(r["decision"]).tolist())
        w = "A" if d == sorted(A) else ("B" if d == sorted(B) else ("other" if r["success"] else "fail"))
        out.append((float(g[A].sum() - g[B].sum()), w))
    return tuple(out)


def day29_strip() -> str:
    data = relay_tables()
    f = Fig(330, 150, "Each dot is one random table of memory strengths, placed by the total strength of "
                      "the right-then-down edges minus that of the down-then-right edges. Top row: "
                      "right-then-down won; bottom row: down-then-right won. Six coloured dots are exceptions.")
    P = Plot(f, 92, 14, 226, 76, (-1.4, 1.4), (0, 1))
    P.axes([-1, 0, 1], [], xlabel="difference in total strength", xfmt=signed)
    f.line(P.X(0), P.Y(1), P.X(0), P.Y(0), "grey", dash=True)
    for y, w, label in ((0.72, "A", "right, down"), (0.28, "B", "down, right")):
        f.text(P.X(-1.4) - 8, P.Y(y) + 4, label, "lbl small", anchor="end")
        for d, win in data:
            if win != w:
                continue
            wrong = (d > 0) != (w == "A")
            P.point(d, y, "acc-fill" if wrong else "dot", r=3.4 if wrong else 2.2)
    return f.svg()


# ---------------------------------------------------------------- day 30: time to break a near-tie
UNDAMPED30 = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
DAMPED30 = [3, 3, 3, 3, 11, 11, 17, 18, 18, 25, 25, 26]       # beta = 0.3


def day30_times() -> str:
    f = Fig(330, 250, "Iterations to break a near-tie against 1/epsilon, from 2 to 4096, on logarithmic "
                      "scales. Undamped BP needs 4/epsilon, from 8 to 16384. Damped BP with beta = 0.3 "
                      "(coloured) needs between 3 and 26.")
    P = Plot(f, 54, 24, 250, 170, (0.5, 12.5), (1, 30000), logy=True)
    P.axes([1, 4, 8, 12], [1, 10, 100, 1000, 10000], xlabel="1/ε", ylabel="iterations",
           xfmt=lambda k: str(2 ** k), yfmt=lambda v: f"{v:,}".replace(",", " "))
    ks = list(range(1, 13))
    P.curve(ks, UNDAMPED30, "ink")
    P.curve(ks, DAMPED30, "acc")
    for k, u, d in zip(ks, UNDAMPED30, DAMPED30):
        P.point(k, u, "dot", r=2.6)
        P.point(k, d, "acc-fill", r=2.6)
    f.text(P.X(6.6), P.Y(2600), "undamped", "lbl small", anchor="end")
    f.text(P.X(12), P.Y(55), "damped", "lbl small", anchor="end")
    return f.svg()


# ---------------------------------------------------------------- day 31: a tie without a forcing symmetry
RRD = path_edges((1, 1), "RRD")
RDR = path_edges((1, 1), "RDR")
DRR = path_edges((1, 1), "DRR")


def day31_solution() -> str:
    f = Fig(340, 340, "The three minimum-weight errors consistent with checks (1, 1) and (2, 3): right-right-down, "
                      "right-down-right and down-right-right, seven edges in all. The edge from (1, 2) "
                      "downwards, used only by right-down-right, is coloured.")
    torus(f, 5, 44, 40, 56, errors=set(RRD) | set(DRR), focus=set(RDR) - set(RRD) - set(DRR),
          lit={(1, 1), (2, 3)}, lit_cls="chk lit-ink")
    return f.svg()
