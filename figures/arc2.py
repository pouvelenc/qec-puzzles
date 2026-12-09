"""Figures for arc 2: strings and loops on the toric and planar codes.

Checks are squares at the vertices; bits are the edges between them.
Edges are named ('h', r, c) for the edge from (r, c) to the right and ('v', r, c) for
the edge from (r, c) downwards. On the planar code, ('h', r, k) with k = 0 is the
left boundary edge and k = C the right one, as in verify/codes.py.
"""
from __future__ import annotations

from .svg import Fig

SQ = 11


def _edge_cls(key, errors, focus, faint_edges=()):
    if key in focus:
        return "acc thick"
    if key in errors:
        return "err"
    return "st"


def torus(f: Fig, L: int, x0: float, y0: float, step: float, errors=(), focus=(), lit=(),
          lit_cls="chk lit", labels=True, faces=(), cut=None):
    """An L x L torus. The right column and bottom row of grey squares repeat column 0 and row 0."""
    X = lambda c: x0 + c * step
    Y = lambda r: y0 + r * step
    for (r, c) in faces:
        f.rect(X(c), Y(r), step, step, "face")
    for r in range(L + 1):
        for c in range(L + 1):
            if c < L and r < L + 1 and not (r == L):
                key = ("h", r % L, c)
                f.line(X(c), Y(r), X(c + 1), Y(r), "st")
            if r < L and c < L + 1 and not (c == L):
                f.line(X(c), Y(r), X(c), Y(r + 1), "st")
    # ghost row and column
    for k in range(L + 1):
        f.square(X(L), Y(k), SQ * 0.7, "chk ghost")
        f.square(X(k), Y(L), SQ * 0.7, "chk ghost")
    for r in range(L):
        for c in range(L):
            for key, (xa, ya, xb, yb) in ((("h", r, c), (X(c), Y(r), X(c + 1), Y(r))),
                                         (("v", r, c), (X(c), Y(r), X(c), Y(r + 1)))):
                cls = _edge_cls(key, errors, focus)
                if cls != "st":
                    f.line(xa, ya, xb, yb, cls)
                    # an edge leaving the picture re-enters on the other side: draw its copy
                    if key[0] == "h" and c == L - 1:
                        pass
    if cut is not None:  # a dashed line crossing the horizontal edges between columns cut and cut+1
        xc = X(cut + 0.5)
        f.line(xc, Y(-0.45), xc, Y(L + 0.45), "cut", dash=True)
    for r in range(L):
        for c in range(L):
            f.square(X(c), Y(r), SQ, lit_cls if (r, c) in lit else "chk")
    if labels:
        for k in range(L):
            f.text(X(k), Y(-0.55), str(k), "lbl small")
            f.text(X(-0.5), Y(k) + 4, str(k), "lbl small")


def planar(f: Fig, C: int, R: int, x0: float, y0: float, step: float, errors=(), focus=(), lit=(),
           lit_cls="chk lit", labels=True, ink_edges=(), row0=0, extra=(), dashed_extra=()):
    """Planar code: R rows of C checks; boundary edges run to the grey lines left and right."""
    X = lambda c: x0 + c * step
    Y = lambda r: y0 + r * step
    xl, xr = X(-1), X(C)
    f.line(xl, Y(-0.4), xl, Y(R - 0.6), "bound")
    f.line(xr, Y(-0.4), xr, Y(R - 0.6), "bound")
    segs = []
    for r in range(R):
        for k in range(C + 1):
            segs.append((("h", r, k), (X(k - 1), Y(r), X(k), Y(r))))
    for r in range(R - 1):
        for c in range(C):
            segs.append((("v", r, c), (X(c), Y(r), X(c), Y(r + 1))))
    for key in dashed_extra:                       # extra edges, e.g. diagonals: ('d', r, k) from (r, k-1) to (r+1, k)
        segs.append((key, (X(key[2] - 1), Y(key[1]), X(key[2]), Y(key[1] + 1))))
    for key, (xa, ya, xb, yb) in segs:
        f.line(xa, ya, xb, yb, "st", dash=key[0] == "d")
    for key, (xa, ya, xb, yb) in segs:
        if key in ink_edges:
            f.line(xa, ya, xb, yb, "ink")
    for key, (xa, ya, xb, yb) in segs:
        cls = _edge_cls(key, errors, focus)
        if cls != "st":
            f.line(xa, ya, xb, yb, cls)
    for r in range(R):
        for c in range(C):
            f.square(X(c), Y(r), SQ, lit_cls if (r, c) in lit else "chk")
    if labels:
        for c in range(C):
            f.text(X(c), Y(-0.6), str(c), "lbl small")
        for r in range(R):
            f.text(X(-1) - 10, Y(r) + 4, str(r + row0), "lbl small", anchor="end")


def path_edges(start, moves):
    """Edges of a lattice path from start = (r, c); moves is a string of R, L, D, U (no wrapping)."""
    r, c = start
    out = []
    for m in moves:
        if m == "R":
            out.append(("h", r, c)); c += 1
        elif m == "L":
            c -= 1; out.append(("h", r, c))
        elif m == "D":
            out.append(("v", r, c)); r += 1
        elif m == "U":
            r -= 1; out.append(("v", r, c))
    return out


# ---------------------------------------------------------------- day 6
T_SHAPE = [("h", 2, 1), ("h", 2, 2), ("v", 2, 2)]
WRAP = [("h", 0, 4), ("v", 0, 0)]


def day06_error() -> str:
    f = Fig(340, 340, "A 5 by 5 torus with five flipped edges: three meeting at check (2, 2), "
                      "and two joined at check (0, 0) through the right-hand side.")
    torus(f, 5, 44, 40, 56, errors=set(T_SHAPE + WRAP))
    return f.svg()


def day06_lit() -> str:
    f = Fig(340, 340, "The same torus with checks (1, 1) and (3, 3) unsatisfied.")
    torus(f, 5, 44, 40, 56, lit={(1, 1), (3, 3)})
    return f.svg()


def day06_solution() -> str:
    f = Fig(340, 340, "The error and the six checks it leaves unsatisfied.")
    lit = {(0, 4), (1, 0), (2, 1), (2, 2), (2, 3), (3, 2)}
    torus(f, 5, 44, 40, 56, errors=set(T_SHAPE + WRAP), lit=lit)
    return f.svg()


# ---------------------------------------------------------------- day 7
PATH_A = path_edges((1, 1), "RRDD")
PATH_B = path_edges((1, 1), "DDRR")


def day07_loop() -> str:
    f = Fig(340, 340, "Two minimum-weight errors consistent with checks (1, 1) and (3, 3): right-right-down-down and "
                      "down-down-right-right. Together they form a closed loop.")
    torus(f, 5, 44, 40, 56, errors=set(PATH_A) | set(PATH_B), lit={(1, 1), (3, 3)}, lit_cls="chk lit-ink")
    return f.svg()


def day07_faces() -> str:
    f = Fig(340, 340, "The loop is the boundary of the four shaded plaquettes.")
    torus(f, 5, 44, 40, 56, focus=set(PATH_A) | set(PATH_B), faces={(1, 1), (1, 2), (2, 1), (2, 2)})
    return f.svg()


# ---------------------------------------------------------------- day 8
LOOP_H = [("h", 2, c) for c in range(5)]


def day08_loop() -> str:
    f = Fig(340, 340, "A loop of five edges along row 2. It leaves the picture on the right and "
                      "comes back in on the left.")
    torus(f, 5, 44, 40, 56, focus=set(LOOP_H))
    return f.svg()


def day08_cut() -> str:
    f = Fig(340, 340, "The dashed line crosses the five edges between columns 0 and 1. The "
                      "plaquette crosses it twice; the long loop crosses it once.")
    torus(f, 5, 44, 40, 56, focus=set(LOOP_H), errors=set(path_edges((0, 0), "RDLU")), cut=0)
    return f.svg()


# ---------------------------------------------------------------- day 9
def day09_lit() -> str:
    f = Fig(250, 250, "A 3 by 3 torus with checks (0, 0) and (0, 1) unsatisfied.")
    torus(f, 3, 44, 44, 62, lit={(0, 0), (0, 1)})
    return f.svg()


def day09_classes() -> str:
    """Small multiples: one minimum-weight error per logical class."""
    f = Fig(344, 360, "One minimum-weight error in each logical class: weights 1, 2, 4 and 5.")
    panels = [
        ("weight 1", [("h", 0, 0)]),
        ("weight 2", [("h", 0, 1), ("h", 0, 2)]),                          # the long way round
        ("weight 4", [("h", 0, 0), ("v", 0, 2), ("v", 1, 2), ("v", 2, 2)]),   # edge plus a far loop
        ("weight 5", [("h", 0, 1), ("h", 0, 2)] + path_edges((0, 1), "DDD")),
    ]
    for i, (name, edges) in enumerate(panels):
        x0 = 26 + (i % 2) * 178
        y0 = 38 + (i // 2) * 182
        f.text(x0 - 14, y0 - 22, name, "lbl", anchor="start")
        torus(f, 3, x0, y0, 44, focus=set(edges), lit={(0, 0), (0, 1)}, lit_cls="chk lit-ink", labels=False)
    return f.svg()


# ---------------------------------------------------------------- day 10
def day10_lit() -> str:
    f = Fig(300, 300, "A planar code with 5 rows of 4 checks. Check (2, 1) is unsatisfied. The grey "
                      "vertical lines on the left and right are the boundaries.")
    planar(f, 4, 5, 76, 44, 52, lit={(2, 1)})
    return f.svg()


def day10_solution() -> str:
    f = Fig(300, 300, "The minimum-weight error consistent with the unsatisfied check (coloured) and one undetectable "
                      "string that changes the logical state (black).")
    planar(f, 4, 5, 76, 44, 52, lit={(2, 1)}, lit_cls="chk lit-ink",
           focus={("h", 2, 0), ("h", 2, 1)}, errors={("h", 4, k) for k in range(5)})
    return f.svg()


# ---------------------------------------------------------------- day 11
def day11_lit() -> str:
    f = Fig(330, 290, "A planar code with 7 rows of 6 checks. Checks (1, 2) and (4, 4) are unsatisfied.")
    planar(f, 6, 7, 64, 28, 40, lit={(1, 2), (4, 4)})
    return f.svg()


def day11_solution() -> str:
    rect = set()
    for r in range(1, 5):
        for c in range(2, 4):
            rect.add(("h", r, c + 1))
    for r in range(1, 4):
        for c in range(2, 5):
            rect.add(("v", r, c))
    f = Fig(330, 290, "The single minimum-weight error that ends on the boundaries (coloured), and "
                      "the rectangle of edges that the ten minimum-weight paths between the checks run through.")
    planar(f, 6, 7, 64, 28, 40, lit={(1, 2), (4, 4)}, lit_cls="chk lit-ink", ink_edges=rect,
           focus={("h", 1, 0), ("h", 1, 1), ("h", 1, 2), ("h", 4, 5), ("h", 4, 6)})
    return f.svg()
