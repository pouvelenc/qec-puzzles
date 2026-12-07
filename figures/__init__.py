"""Registry of figures: the name used in "@figure name" -> a function returning SVG."""
from . import arc1, arc2, arc3, arc4, arc5


def _collect(*modules):
    out = {}
    for m in modules:
        for name in dir(m):
            if name.startswith("day"):
                out[name.replace("_", "-")] = getattr(m, name)
    return out


FIGURES = _collect(arc1, arc2, arc3, arc4, arc5)
