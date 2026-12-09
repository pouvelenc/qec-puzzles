"""Figures for arc 1: the repetition code as a row of bits and checks."""
from __future__ import annotations

import math

from .svg import Fig, Plot

STEP = 76          # distance between a bit and the next bit
R = 11             # bit radius
S = 18             # check square side


def chain(fig: Fig, n: int, y: float, lit=(), flipped=(), x0=12.0, labels=True,
          lit_cls="chk lit", probs=None, quiet=(), step=STEP, r=R, sq=S):
    """Draw n bits and n-1 checks in a row. Bits are circles, checks squares."""
    xs = [x0 + i * step for i in range(n)]
    fig.line(xs[0], y, xs[-1], y, "st")
    for i in range(n - 1):
        cx = (xs[i] + xs[i + 1]) / 2
        fig.square(cx, y, sq, lit_cls if i in lit else "chk")
        if labels:
            fig.sym(cx, y - 18, "s", str(i), "lbl")
    for i, x in enumerate(xs):
        cls = "bit on" if i in flipped else ("bit quiet" if i in quiet else "bit")
        fig.circle(x, y, r, cls)
        if labels:
            fig.sym(x, y + 30, "b", str(i), "lbl")
        if probs:
            fig.text(x, y + 50, probs[i], "lbl small", italic=True)
    return xs


def day01_row() -> str:
    f = Fig(12 + 4 * STEP + 12, 70, "Five bits in a row with four checks between them; checks 0 and 3 are unsatisfied.")
    chain(f, 5, 28, lit={0, 3})
    return f.svg()


def day02_pair() -> str:
    f = Fig(12 + 4 * STEP + 12, 150,
            "The two errors consistent with syndrome 1001: bits 1, 2 and 3 flipped, or bits 0 and 4 flipped.")
    chain(f, 5, 28, lit={0, 3}, flipped={1, 2, 3}, lit_cls="chk lit-ink")
    chain(f, 5, 110, lit={0, 3}, flipped={0, 4}, lit_cls="chk lit-ink")
    return f.svg()


def day03_quiet() -> str:
    f = Fig(12 + 4 * STEP + 12, 92,
            "Five bits; bits 2 and 3 flip with probability q, the others with p. Checks 1 and 3 are unsatisfied.")
    chain(f, 5, 28, lit={1, 3}, probs=["p", "p", "q", "q", "p"], quiet={2, 3})
    return f.svg()


def day03_lengths() -> str:
    """The row redrawn: checks are dots, bits are segments as long as their weight."""
    wp, wq = math.log(0.95 / 0.05), math.log(0.999 / 0.001)
    w = [wp, wp, wq, wq, wp]
    scale = 336 / sum(w)
    f = Fig(348, 96, "The row redrawn with each bit as a segment whose length is its weight. "
                     "The route through bits 0, 1 and 4 is shorter than the route through bits 2 and 3.")
    y, x = 40, 6.0
    xs = [x]
    for wj in w:
        x += wj * scale
        xs.append(x)
    f.line(xs[0], y - 12, xs[0], y + 12, "ink")       # the two ends of the row
    f.line(xs[-1], y - 12, xs[-1], y + 12, "ink")
    for j in range(5):
        cls = "acc thick" if j in (0, 1, 4) else "st"
        f.line(xs[j], y, xs[j + 1], y, cls)
        f.sym((xs[j] + xs[j + 1]) / 2, y - 12, "b", str(j), "lbl")
        f.text((xs[j] + xs[j + 1]) / 2, y + 28, f"{w[j]:.1f}", "lbl small")
    for i in range(4):
        f.square(xs[i + 1], y, 13, "chk lit-ink" if i in (1, 3) else "chk")
    f.text(174, y + 52, "weight of each bit", "lbl small")
    return f.svg()


def day04_lambda() -> str:
    """The large-d suppression factor 1/(4p(1-p)) against p, falling to 1 at threshold."""
    ps = [0.02 + i * (0.5 - 0.02) / 200 for i in range(201)]
    f = Fig(350, 232, "The suppression factor of long rows, 1/(4p(1-p)), against p. "
                      "It falls to 1 at p = 1/2.")
    pl = Plot(f, 40, 26, 296, 166, (0, 0.5), (0.8, 15), logy=True)
    pl.axes([0, 0.1, 0.2, 0.3, 0.4, 0.5], [1, 2, 5, 10],
            xlabel="flip probability p", ylabel="suppression factor",
            xfmt=lambda t: f"{t:g}", yfmt=lambda t: f"{t:g}")
    f.line(pl.X(0), pl.Y(1), pl.X(0.5), pl.Y(1), "st", dash=True)
    pl.curve(ps, [1 / (4 * p * (1 - p)) for p in ps], "ink")
    pl.point(0.5, 1, "dot acc-fill", r=5)
    f.text(pl.X(0.5) - 4, pl.Y(1) - 12, "threshold", "txt small", anchor="end")
    return f.svg()


def day05_residual() -> str:
    """True error, correction and residual for a failing case."""
    f = Fig(12 + 4 * STEP + 12, 238,
            "A true error 01110, the correction 10001 chosen by the decoder, and their sum 11111.")
    rows = [("true error", {1, 2, 3}, {0, 3}), ("correction", {0, 4}, {0, 3}), ("residual", {0, 1, 2, 3, 4}, set())]
    for k, (name, flipped, lit) in enumerate(rows):
        y = 36 + k * 82
        f.text(0, y - 24, name, "lbl", anchor="start")
        xs = chain(f, 5, y, lit=lit, flipped=flipped if k < 2 else set(), lit_cls="chk lit-ink", labels=False)
        if k == 2:
            for x in xs:
                f.circle(x, y, R, "bit on-acc")
    return f.svg()
