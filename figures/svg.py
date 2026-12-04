"""A small SVG writer for the puzzle figures.

Figures carry CSS classes only, never colours, so style.css decides the look:
  structure  .st (grey lines), .st-thin
  data       .err (a flipped bit or error string, thick ink), .ink (ink lines)
  focus      .acc (the one thing to look at, in the accent)
  nodes      .bit / .bit.on (circle, open or filled), .chk / .chk.lit (square)
  text       .lbl (muted), .txt (ink), .small
Coordinates are in viewBox units; a figure about 360 units wide renders at
roughly one unit per CSS pixel on a phone.
"""
from __future__ import annotations

import html
import math


def _f(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


class Fig:
    def __init__(self, width: float, height: float, label: str, pad: float = 6):
        self.w, self.h, self.label, self.pad = width, height, label, pad
        self.parts: list[str] = []

    # primitives ------------------------------------------------------------
    def line(self, x1, y1, x2, y2, cls="st", dash=False):
        d = ' stroke-dasharray="5 4"' if dash else ""
        self.parts.append(f'<line class="{cls}" x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}"{d}/>')

    def polyline(self, pts, cls="st", dash=False):
        d = ' stroke-dasharray="5 4"' if dash else ""
        p = " ".join(f"{_f(x)},{_f(y)}" for x, y in pts)
        self.parts.append(f'<polyline class="{cls}" points="{p}"{d}/>')

    def path(self, d: str, cls="st"):
        self.parts.append(f'<path class="{cls}" d="{d}"/>')

    def circle(self, x, y, r, cls="bit"):
        self.parts.append(f'<circle class="{cls}" cx="{_f(x)}" cy="{_f(y)}" r="{_f(r)}"/>')

    def rect(self, x, y, w, h, cls="chk"):
        self.parts.append(f'<rect class="{cls}" x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}"/>')

    def square(self, x, y, s, cls="chk"):
        self.rect(x - s / 2, y - s / 2, s, s, cls)

    def text(self, x, y, s, cls="lbl", anchor="middle", italic=False):
        it = ' font-style="italic"' if italic else ""
        self.parts.append(f'<text class="{cls}" x="{_f(x)}" y="{_f(y)}" text-anchor="{anchor}"{it}>'
                          f'{html.escape(s)}</text>')

    def sym(self, x, y, base, sub="", cls="txt", anchor="middle", sup=""):
        """An italic symbol with an optional upright subscript, e.g. b with 0 below."""
        parts = f'<tspan font-style="italic">{html.escape(base)}</tspan>'
        if sub:
            parts += f'<tspan class="sub" dy="0.3em">{html.escape(sub)}</tspan>'
        self.parts.append(f'<text class="{cls}" x="{_f(x)}" y="{_f(y)}" text-anchor="{anchor}">{parts}</text>')

    def arrow(self, x1, y1, x2, y2, cls="ink", head=7):
        self.line(x1, y1, x2, y2, cls)
        a = math.atan2(y2 - y1, x2 - x1)
        p1 = (x2 - head * math.cos(a - 0.4), y2 - head * math.sin(a - 0.4))
        p2 = (x2 - head * math.cos(a + 0.4), y2 - head * math.sin(a + 0.4))
        self.polyline([p1, (x2, y2), p2], cls)

    def svg(self) -> str:
        p = self.pad
        return (f'<svg viewBox="{_f(-p)} {_f(-p)} {_f(self.w + 2 * p)} {_f(self.h + 2 * p)}" '
                f'role="img" aria-label="{html.escape(self.label)}">' + "".join(self.parts) + "</svg>")


# ---------------------------------------------------------------- plots

class Plot:
    """Axes for a simple line plot inside a Fig: linear x, linear or log y."""

    def __init__(self, fig: Fig, x0, y0, w, h, xlim, ylim, logy=False):
        self.fig, self.x0, self.y0, self.w, self.h = fig, x0, y0, w, h
        self.xlim, self.ylim, self.logy = xlim, ylim, logy

    def X(self, x):
        a, b = self.xlim
        return self.x0 + (x - a) / (b - a) * self.w

    def Y(self, y):
        a, b = self.ylim
        if self.logy:
            y, a, b = math.log10(y), math.log10(a), math.log10(b)
        return self.y0 + self.h - (y - a) / (b - a) * self.h

    def axes(self, xticks, yticks, xlabel="", ylabel="", xfmt=str, yfmt=str, italic=False):
        f = self.fig
        f.line(self.x0, self.y0 + self.h, self.x0 + self.w, self.y0 + self.h, "axis")
        f.line(self.x0, self.y0, self.x0, self.y0 + self.h, "axis")
        for t in xticks:
            x = self.X(t)
            f.line(x, self.y0 + self.h, x, self.y0 + self.h + 4, "axis")
            f.text(x, self.y0 + self.h + 17, xfmt(t), "lbl small")
        for t in yticks:
            y = self.Y(t)
            f.line(self.x0 - 4, y, self.x0, y, "axis")
            f.text(self.x0 - 7, y + 4, yfmt(t), "lbl small", anchor="end")
        if xlabel:
            f.text(self.x0 + self.w, self.y0 + self.h + 34, xlabel, "lbl", anchor="end", italic=italic)
        if ylabel:  # horizontal, above the axis, as in the profile
            f.text(self.x0 - 7, self.y0 - 12, ylabel, "lbl", anchor="start", italic=italic)

    def curve(self, xs, ys, cls="ink"):
        self.fig.polyline([(self.X(x), self.Y(y)) for x, y in zip(xs, ys)], cls)

    def point(self, x, y, cls="dot", r=3.5):
        self.fig.circle(self.X(x), self.Y(y), r, cls)
