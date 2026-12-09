"""Figures for arc 4: belief propagation by hand."""
from __future__ import annotations

from .arc1 import chain
from .arc2 import path_edges, torus
from .svg import Fig, Plot

MINUS = "−"


def num(x: float, plus=False) -> str:
    s = f"{abs(x):.1f}"
    if x < 0:
        return MINUS + s
    return ("+" + s) if plus else s


# ---------------------------------------------------------------- day 18
BITS18 = [50, 130, 210, 290]


def _check4(f: Fig, values, lit_cls="chk lit", focus=None, plus=False):
    cx, cy, by = 170, 30, 124
    for j, x in enumerate(BITS18):
        f.line(cx, cy, x, by, "acc thick" if j == focus else "st")
    f.square(cx, cy, 20, lit_cls)
    f.sym(cx + 22, cy + 5, "s", "", "lbl", anchor="start")
    for j, (x, v) in enumerate(zip(BITS18, values)):
        f.circle(x, by, 11, "bit")
        f.sym(x, by + 32, "b", str(j), "lbl")
        t = 0.58
        lx, ly = cx + t * (x - cx), cy + t * (by - cy)
        right = x > cx
        f.text(lx + (9 if right else -9), ly + 4, num(v, plus), "txt", anchor="start" if right else "end")


def day18_check() -> str:
    f = Fig(340, 160, "An unsatisfied check s on four bits. The bits have sent it 2.0, 0.5, 3.0 and 1.0.")
    _check4(f, [2.0, 0.5, 3.0, 1.0])
    return f.svg()


def day18_solution() -> str:
    f = Fig(340, 160, "The messages the unsatisfied check sends back in part 1: minus 0.5, minus 1.0, minus 0.5 "
                      "and minus 0.5. The edge to bit 1, the bit with the smallest magnitude, is coloured.")
    _check4(f, [-0.5, -1.0, -0.5, -0.5], lit_cls="chk lit-ink", focus=1)
    return f.svg()


# ---------------------------------------------------------------- day 19
def day19_row() -> str:
    f = Fig(300, 100, "Three bits in a row with priors 1.5, 2.5 and 2.0. Check s0 is unsatisfied.")
    xs = chain(f, 3, 30, lit={0}, x0=74)
    f.text(0, 30 + 56, "prior", "lbl small", anchor="start")
    for x, lam in zip(xs, [1.5, 2.5, 2.0]):
        f.text(x, 30 + 56, num(lam), "txt")
    return f.svg()


def day19_echo() -> str:
    f = Fig(330, 210, "The marginal of the first bit over six iterations. With extrinsic messages it "
                      "stays at 4; when each bit sends its whole marginal it keeps growing.")
    P = Plot(f, 44, 24, 270, 140, (0.5, 6.5), (0, 14))
    P.axes(range(1, 7), [0, 4, 8, 12], xlabel="iteration", ylabel="marginal of the first bit")
    ts = list(range(1, 7))
    echo = [4, 5, 8, 9, 12, 13]
    P.curve(ts, [4] * 6, "ink")
    P.curve(ts, echo, "acc")
    for t, m in zip(ts, echo):
        P.point(t, m, "acc-fill")
        P.point(t, 4, "dot")
    f.text(P.X(6) + 2, P.Y(4) - 10, "extrinsic", "lbl small", anchor="end")
    f.text(P.X(5) - 8, P.Y(12.6), "whole marginal", "lbl small", anchor="end")
    return f.svg()


# ---------------------------------------------------------------- day 20
def day20_row() -> str:
    f = Fig(330, 70, "Nine bits in a row with eight checks between them. Only check s3 is unsatisfied.")
    chain(f, 9, 28, lit={3}, x0=10, step=38.5, r=7.5, sq=11)
    return f.svg()


def day20_marginal() -> str:
    f = Fig(330, 220, "BP's marginal of the first bit after each iteration: 4, 6, 8, 6, 4, 2, 0 and "
                      "minus 2. It turns at iteration 4, when the unsatisfied check enters its computation tree, "
                      "and is negative from iteration 8.")
    P = Plot(f, 44, 24, 270, 150, (0.5, 8.5), (-3, 9))
    P.axes(range(1, 9), [-2, 0, 2, 4, 6, 8], xlabel="iteration", ylabel="marginal of the first bit",
           yfmt=lambda v: (MINUS + str(-v)) if v < 0 else str(v))
    f.line(P.X(0.5), P.Y(0), P.X(8.5), P.Y(0), "grey", dash=True)
    ts = list(range(1, 9))
    ms = [4, 6, 8, 6, 4, 2, 0, -2]
    P.curve(ts, ms, "ink")
    for t, m in zip(ts, ms):
        P.point(t, m, "acc-fill" if t == 8 else "dot", r=4.5 if t == 8 else 3.5)
    return f.svg()


# ---------------------------------------------------------------- day 21
FACE = {"v0": (96, 46), "v1": (236, 46), "v2": (236, 186), "v3": (96, 186)}
EDGES21 = [("v0", "v1"), ("v1", "v2"), ("v2", "v3"), ("v3", "v0")]


def day21_face() -> str:
    f = Fig(330, 230, "One plaquette cut out of the lattice: four edges e0 to e3 between four corner "
                      "checks v0 to v3. Opposite corners v0 and v2 are unsatisfied.")
    off = {0: (0, -12), 1: (14, 5), 2: (0, 24), 3: (-14, 5)}
    for k, (u, v) in enumerate(EDGES21):
        (x1, y1), (x2, y2) = FACE[u], FACE[v]
        f.line(x1, y1, x2, y2, "st")
        dx, dy = off[k]
        f.sym((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, "e", str(k), "lbl",
              anchor="start" if dx > 0 else ("end" if dx < 0 else "middle"))
    for name, (x, y) in FACE.items():
        f.square(x, y, 15, "chk lit" if name in ("v0", "v2") else "chk")
        left = x < 170
        top = y < 100
        f.sym(x + (-16 if left else 16), y + (-10 if top else 22), "v", name[1], "lbl",
              anchor="end" if left else "start")
    return f.svg()


def day21_orbit() -> str:
    f = Fig(330, 250, "The messages (a, b) start at (2, 2) and visit four points, a quarter turn per "
                      "iteration, around the fixed point (2, 0), shown coloured. The dashed line is where "
                      "the marginal is zero.")
    P = Plot(f, 44, 24, 260, 180, (-1, 5), (-3, 3))
    P.axes(range(0, 5), [-2, 0, 2], xlabel="a", ylabel="b", italic=True,
           yfmt=lambda v: (MINUS + str(-v)) if v < 0 else str(v))
    f.line(P.X(-1), P.Y(-3), P.X(5), P.Y(3), "grey", dash=True)
    f.text(P.X(4.15), P.Y(1.25), "M = 0", "lbl small", anchor="start", italic=True)
    pts = [(2, 2), (4, 0), (2, -2), (0, 0)]
    for k in range(4):
        (x1, y1), (x2, y2) = pts[k], pts[(k + 1) % 4]
        X1, Y1, X2, Y2 = P.X(x1), P.Y(y1), P.X(x2), P.Y(y2)
        dx, dy = X2 - X1, Y2 - Y1
        n = (dx * dx + dy * dy) ** 0.5
        f.arrow(X1 + 10 * dx / n, Y1 + 10 * dy / n, X2 - 10 * dx / n, Y2 - 10 * dy / n, "ink", head=6)
    for k, (x, y) in enumerate(pts):
        P.point(x, y, "dot")
        lx = {0: (0, -10), 1: (12, 4), 2: (0, 20), 3: (-12, 4)}[k]
        f.text(P.X(x) + lx[0], P.Y(y) + lx[1], "start" if k == 0 else str(k), "lbl small",
               anchor="start" if lx[0] > 0 else ("end" if lx[0] < 0 else "middle"))
    P.point(2, 0, "acc-fill", r=5)
    return f.svg()


# ---------------------------------------------------------------- day 22
PATH_RD = path_edges((1, 1), "RD")
PATH_DR = path_edges((1, 1), "DR")


def day22_lit() -> str:
    f = Fig(340, 340, "The 5 by 5 torus with checks (1, 1) and (2, 2) unsatisfied, at opposite corners of one plaquette.")
    torus(f, 5, 44, 40, 56, lit={(1, 1), (2, 2)})
    return f.svg()


def day22_mirror() -> str:
    f = Fig(340, 340, "The reflection in the diagonal (dashed) keeps both unsatisfied checks in place and "
                      "swaps the two minimum-weight errors.")
    torus(f, 5, 44, 40, 56, errors=set(PATH_RD) | set(PATH_DR), lit={(1, 1), (2, 2)}, lit_cls="chk lit-ink")
    X = lambda c: 44 + c * 56
    Y = lambda r: 40 + r * 56
    f.line(X(-0.35), Y(-0.35), X(5.35), Y(5.35), "acc", dash=True)
    return f.svg()


# ---------------------------------------------------------------- day 23
def _face(f: Fig, lit_cls="chk lit", labels=True):
    off = {0: (0, -12), 1: (14, 5), 2: (0, 24), 3: (-14, 5)}
    for k, (u, v) in enumerate(EDGES21):
        (x1, y1), (x2, y2) = FACE[u], FACE[v]
        f.line(x1, y1, x2, y2, "st")
        if labels:
            dx, dy = off[k]
            f.sym((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, "e", str(k), "lbl",
                  anchor="start" if dx > 0 else ("end" if dx < 0 else "middle"))
    for name, (x, y) in FACE.items():
        f.square(x, y, 15, lit_cls if name in ("v0", "v2") else "chk")
        if labels:
            left, top = x < 170, y < 100
            f.sym(x + (-16 if left else 16), y + (-10 if top else 22), "v", name[1], "lbl",
                  anchor="end" if left else "start")


def day23_trip() -> str:
    f = Fig(330, 230, "The path of the message that e0 sends to v0: through v0, e3, v3, e2, v2, e1 "
                      "and v1, and back to e0.")
    _face(f, lit_cls="chk lit-ink")
    (x0, y0), (x1, y1) = FACE["v0"], FACE["v2"]
    k = 20
    a, b, c, d = x0 + k, y0 + k, x1 - k, y1 - k
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    f.polyline([(mx, b), (a, b), (a, d), (c, d), (c, b), (mx + 14, b)], "acc")
    for (xa, ya, xb, yb) in ((mx - 30, b, mx - 31, b), (a, my - 1, a, my), (mx + 30, d, mx + 31, d),
                             (c, my + 1, c, my)):
        f.arrow(xa, ya, xb, yb, "acc", head=8)
    f.circle(mx, b, 3.5, "acc-fill")
    f.sym(mx, b + 20, "x", "", "txt")
    return f.svg()


E0_NUDGED = [1.75, -2.25, -2.25, 1.25, 1.25, -2.75, -2.75, 0.75, 0.75, -3.25, -3.25, 0.25, 0.25,
             -3.75, -3.75, -0.25, -0.25, -4.25, -4.25, -0.75]


def day23_drift() -> str:
    f = Fig(330, 240, "The marginal of e0 when its prior is lowered by 0.25. It still oscillates up and "
                      "down by about 4, but the oscillation drifts down by 0.5 every four iterations "
                      "(coloured line). From iteration 16 it stays below zero.")
    P = Plot(f, 44, 24, 270, 160, (0.5, 20.5), (-5, 3))
    P.axes([1, 4, 8, 12, 16, 20], [-4, -2, 0, 2], xlabel="iteration", ylabel="marginal of the first edge",
           yfmt=lambda v: (MINUS + str(-v)) if v < 0 else str(v))
    f.line(P.X(0.5), P.Y(0), P.X(20.5), P.Y(0), "grey", dash=True)
    ts = list(range(1, 21))
    P.curve(ts, E0_NUDGED, "st")
    top = lambda t: 1.25 - 0.125 * (t - 4.5)
    P.curve([1, 20], [top(1), top(20)], "acc")
    for t, m in zip(ts, E0_NUDGED):
        P.point(t, m, "dot", r=3)
    return f.svg()


# ---------------------------------------------------------------- day 24
FACE24 = path_edges((1, 1), "RD") + path_edges((1, 1), "DR")


def day24_solution() -> str:
    f = Fig(340, 340, "Only a change to the prior of one of the four coloured edges, the edges of the plaquette between "
                      "the unsatisfied checks, breaks the tie.")
    torus(f, 5, 44, 40, 56, focus=set(FACE24), lit={(1, 1), (2, 2)}, lit_cls="chk lit-ink")
    return f.svg()
