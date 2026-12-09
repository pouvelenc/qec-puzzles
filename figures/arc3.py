"""Figures for arc 3: time, detectors and detector error models."""
from __future__ import annotations

import math

from .arc1 import R as BR, STEP, chain
from .arc2 import planar
from .svg import Fig


def _spacetime(f, R, lit=(), lit_cls="chk lit", **kw):
    planar(f, 4, R, 84, 58, 48, lit=lit, lit_cls=lit_cls, row0=1, **kw)
    f.text(84 - 48 - 12 - 22, 34, "round", "lbl small", anchor="start")
    f.text(84 + 1.5 * 48, 8, "check", "lbl small")


# ---------------------------------------------------------------- day 13
def day13_solution() -> str:
    f = Fig(300, 304, "Detectors in rounds 1 to 5. The measurement error is a vertical edge, the bit flip a "
                      "horizontal one.")
    _spacetime(f, 5, lit={(1, 1), (2, 1), (3, 2), (3, 3)}, lit_cls="chk lit-ink",
               focus={("v", 1, 1), ("h", 3, 3)})
    return f.svg()


# ---------------------------------------------------------------- day 14
def day14_lit() -> str:
    f = Fig(300, 394, "Seven rounds of detectors. The detectors of check 1 in round 2 and of check 3 "
                      "in round 5 have detection events.")
    _spacetime(f, 7, lit={(1, 1), (4, 3)})
    return f.svg()


def day14_solution() -> str:
    rect = set()
    for r in range(1, 5):
        for k in (2, 3):
            rect.add(("h", r, k))
    for r in range(1, 4):
        for c in (1, 2, 3):
            rect.add(("v", r, c))
    f = Fig(300, 394, "The boundary error, three bit flips (coloured), and the rectangle of "
                      "ten joining errors, two bit flips and three measurement errors each.")
    _spacetime(f, 7, lit={(1, 1), (4, 3)}, lit_cls="chk lit-ink", ink_edges=rect,
               focus={("h", 1, 0), ("h", 1, 1), ("h", 4, 4)})
    return f.svg()


# ---------------------------------------------------------------- day 15
def day15_schedule() -> str:
    """One round: in step A each check reads its left bit, in step B its right bit."""
    f = Fig(12 + 4 * STEP + 12, 190, "In step A every check reads the bit on its left; in step B, "
                                     "the bit on its right.")
    for k, (name, side) in enumerate((("step A", 0), ("step B", 1))):
        y = 44 + k * 90
        f.text(0, y - 30, name, "lbl", anchor="start")
        xs = chain(f, 5, y, labels=False)
        for i in range(4):
            cx = (xs[i] + xs[i + 1]) / 2
            bx = xs[i + side]
            f.path(f"M {bx:.1f} {y - BR - 3:.1f} Q {(bx + cx) / 2:.1f} {y - 34:.1f} {cx:.1f} {y - 13:.1f}", "ink")
            sgn = 1 if side == 0 else -1
            f.polyline([(cx - sgn * 6, y - 19), (cx, y - 12.5), (cx + sgn * 1.5, y - 20.5)], "ink")
    return f.svg()


def day15_solution() -> str:
    diags = {("d", r, k) for r in range(6) for k in range(1, 4)}
    f = Fig(300, 394, "The spacetime graph with the new diagonal edges (dashed). The minimum-weight "
                      "error joining the two detection events is two diagonals.")
    _spacetime(f, 7, lit={(2, 0), (4, 2)}, lit_cls="chk lit-ink", dashed_extra=diags,
               focus={("d", 2, 1), ("d", 3, 2)})
    return f.svg()


# ---------------------------------------------------------------- day 16
TRI = {  # positions of the seven bits of the triangle
    "a": (170, 30), "b": (30, 272), "c": (310, 272),
    "ab": (100, 151), "bc": (170, 272), "ca": (240, 151), "o": (170, 192),
}
FACES = {1: ["a", "ca", "o", "ab"], 2: ["b", "ab", "o", "bc"], 3: ["c", "bc", "o", "ca"]}
FACE_LABEL = {1: (170, 125), 2: (108, 226), 3: (232, 226)}


def _triangle(f, lit=(), on=(), acc=(), labels=True):
    for k, names in FACES.items():
        pts = " ".join(f"{TRI[n][0]},{TRI[n][1]}" for n in names)
        f.parts.append(f'<polygon class="{"facelit" if k in lit else "face"}" points="{pts}"/>')
    edges = [("a", "ab"), ("ab", "b"), ("b", "bc"), ("bc", "c"), ("c", "ca"), ("ca", "a"),
             ("ab", "o"), ("bc", "o"), ("ca", "o")]
    for u, v in edges:
        f.line(*TRI[u], *TRI[v], "st")
    for n, (x, y) in TRI.items():
        cls = "bit on-acc" if n in acc else ("bit on" if n in on else "bit")
        f.circle(x, y, 11, cls)
    if labels:
        for k, (x, y) in FACE_LABEL.items():
            f.text(x, y + 5, str(k), "txt")


def day16_triangle() -> str:
    f = Fig(340, 300, "Seven bits at the corners, edge midpoints and centre of a triangle. "
                      "Each of the three shaded faces is a check on its four bits.")
    _triangle(f)
    return f.svg()


def day16_solution() -> str:
    f = Fig(340, 300, "All three checks unsatisfied. The centre bit alone is consistent with this syndrome (coloured); "
                      "so is a midpoint with the opposite corner (black).")
    _triangle(f, on={"ab", "c"}, acc={"o"})
    return f.svg()
