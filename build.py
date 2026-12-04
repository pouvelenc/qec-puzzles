"""Build the puzzle site.

    python build.py                      # puzzles up to today (Europe/Stockholm) -> _site/
    python build.py --today 2026-12-07   # as if it were 7 December
    python build.py --all --out _preview # every puzzle, for a local preview

A puzzle is a Markdown file puzzles/YYYY-MM-DD.md with YAML front matter
(title, arc, new_idea) and sections: the puzzle, "## Hint" (three times),
"## Solution", "## Afterwards" and an optional "## Check in bplab".
A line "@figure name: caption" inserts the SVG drawn by figures.FIGURES[name].
TeX between $...$ or $$...$$ is converted to MathML by Temml at build time.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from figures import FIGURES  # noqa: E402

TZ = ZoneInfo("Europe/Stockholm")
SITE_TITLE = "QEC puzzles"
FIRST_DAY = dt.date(2026, 12, 1)
ORDINALS = ["first", "second", "third", "fourth", "fifth"]


# ---------------------------------------------------------------- math

class Math:
    """Collects TeX while pages render, then converts it all in one Temml call."""

    def __init__(self):
        self.items: list[dict] = []

    def placeholder(self, tex: str, display: bool) -> str:
        self.items.append({"tex": tex.strip(), "display": display})
        return f"\x00M{len(self.items) - 1}\x00"

    def convert(self) -> list[str]:
        if not self.items:
            return []
        out = subprocess.run(
            ["node", str(ROOT / "tools/tex2mathml.mjs")],
            input=json.dumps(self.items).encode(),
            capture_output=True, check=False, cwd=ROOT,
        )
        if out.returncode:
            sys.exit(out.stderr.decode())
        return json.loads(out.stdout)

    def fill(self, text: str, mathml: list[str]) -> str:
        # keep punctuation that follows inline maths on the same line as the maths
        text = re.sub("(\x00M\\d+\x00)([,.;:!?)]+)", r'<span class="nb">\1\2</span>', text)
        return re.sub("\x00M(\\d+)\x00", lambda m: mathml[int(m.group(1))], text)


MATH = Math()


def markdown() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"typographer": True, "html": True})
    md.enable(["replacements", "smartquotes", "table"])
    dollarmath_plugin(
        md, allow_space=True, allow_digits=False, double_inline=True,
        renderer=lambda content, opts: MATH.placeholder(content, opts["display_mode"]),
    )
    # The default block renderer wraps display maths in a div with a label;
    # we want the bare MathML element, which Temml marks as display.
    md.add_render_rule("math_block", lambda self, tokens, idx, options, env:
                       f'<div class="display">{MATH.placeholder(tokens[idx].content, True)}</div>\n')
    md.add_render_rule("math_block_label", lambda self, tokens, idx, options, env:
                       f'<div class="display">{MATH.placeholder(tokens[idx].content, True)}</div>\n')
    return md


MD = markdown()
FIG_LINE = re.compile(r"^@figure\s+([\w-]+)\s*(?::\s*(.*))?$", re.M)


def render(text: str) -> str:
    """Markdown -> HTML, with @figure lines replaced by inline SVG figures."""
    figures: list[str] = []

    def stash(m: re.Match) -> str:
        name, caption = m.group(1), (m.group(2) or "").strip()
        if name not in FIGURES:
            sys.exit(f"unknown figure {name!r}")
        cap = f"<figcaption>{MD.renderInline(caption)}</figcaption>" if caption else ""
        figures.append(f'<figure class="fig">{FIGURES[name]()}{cap}</figure>')
        return f"\n\nFIGURE{len(figures) - 1}FIGURE\n\n"

    text = FIG_LINE.sub(stash, text)
    out = MD.render(text)
    return re.sub(r"<p>FIGURE(\d+)FIGURE</p>", lambda m: figures[int(m.group(1))], out)


# ---------------------------------------------------------------- puzzles

@dataclass
class Puzzle:
    date: dt.date
    title: str
    arc: str
    new_idea: str
    body: str
    hints: list[str] = field(default_factory=list)
    solution: str = ""
    afterwards: str = ""
    check: str = ""

    @property
    def day(self) -> int:
        return (self.date - FIRST_DAY).days + 1

    @property
    def slug(self) -> str:
        return f"day-{self.day:02d}.html"

    @property
    def dateline(self) -> str:
        return f"Day {self.day} · {self.date.strftime('%A')} {self.date.day} {self.date.strftime('%B')}"


SECTION = re.compile(r"^## +(.+?) *$", re.M)


def load(path: Path) -> Puzzle:
    raw = path.read_text(encoding="utf8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if not m:
        sys.exit(f"{path}: missing front matter")
    meta, rest = yaml.safe_load(m.group(1)), m.group(2)
    parts = SECTION.split(rest)
    pz = Puzzle(date=dt.date.fromisoformat(path.stem), title=meta["title"], arc=meta["arc"],
                new_idea=meta["new_idea"], body=parts[0].strip())
    for name, text in zip(parts[1::2], parts[2::2]):
        key, text = name.strip().lower(), text.strip()
        if key == "hint":
            pz.hints.append(text)
        elif key == "solution":
            pz.solution = text
        elif key == "afterwards":
            pz.afterwards = text
        elif key == "check in bplab":
            pz.check = text
        else:
            sys.exit(f"{path}: unknown section {name!r}")
    if len(pz.hints) != 3 or not pz.solution or not pz.afterwards:
        sys.exit(f"{path}: needs three hints, a solution and an afterwards question")
    return pz


# ---------------------------------------------------------------- pages

def page(title: str, dateline: str, main: str, nav: str = "") -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<link rel="preload" href="fonts/Redaction-Regular.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="temml.css">
<link rel="stylesheet" href="style.css">
</head>
<body>
<header class="top"><a href="./">{SITE_TITLE}</a><span>{dateline}</span></header>
<main>
{main}
</main>
{nav}
</body>
</html>
"""


def puzzle_page(pz: Puzzle, prev: Puzzle | None, nxt: Puzzle | None) -> str:
    reveal = "".join(
        f'<details class="hint"><summary>Show the {ORDINALS[i]} hint</summary>'
        f'<div class="inner"><p class="label">Hint {i + 1}</p>{render(h)}</div></details>\n'
        for i, h in enumerate(pz.hints))
    reveal += (f'<details class="solution"><summary>Show the solution</summary>'
               f'<div class="inner"><p class="label">Solution</p>{render(pz.solution)}</div></details>\n')
    check = (f'<details class="check"><summary>Check it in bplab</summary>'
             f'<div class="inner">{render(pz.check)}</div></details>') if pz.check else ""
    main = f"""<div class="masthead"></div>
<h1>{MD.renderInline(pz.title)}</h1>
<p class="standfirst">{html.escape(pz.arc)}. New idea: {MD.renderInline(pz.new_idea)}.</p>
<article class="puzzle">
{render(pz.body)}
</article>
<section class="reveal">
{reveal}</section>
<section class="afterwards">
<p class="label">Afterwards</p>
{render(pz.afterwards)}
</section>
{check}"""
    links = [f'<a href="{prev.slug}">← Day {prev.day}</a>' if prev else "<span></span>",
             '<a href="./">All puzzles</a>',
             f'<a href="{nxt.slug}">Day {nxt.day} →</a>' if nxt else "<span></span>"]
    nav = f'<nav class="pager">{"".join(links)}</nav>'
    return page(f"{pz.title} · {SITE_TITLE}", pz.dateline, main, nav)


def index_page(published: list[Puzzle], total: int, today: dt.date) -> str:
    latest = published[-1]
    items, arc = [], None
    for pz in published:
        if pz.arc != arc:
            if arc is not None:
                items.append("</ol>")
            arc = pz.arc
            items.append(f'<h2>{html.escape(arc)}</h2>\n<ol class="days">')
        cls = ' class="latest"' if pz is latest else ""
        items.append(f'<li{cls}><span class="n">{pz.day}</span>'
                     f'<a href="{pz.slug}">{MD.renderInline(pz.title)}</a></li>')
    items.append("</ol>")
    left = total - len(published)
    upcoming = (f"<p class=\"upcoming\">A new puzzle appears every night at midnight, Swedish time. "
                f"{left} more {'puzzle follows' if left == 1 else 'puzzles follow'} this month.</p>"
                if left else "")
    main = f"""<div class="masthead"></div>
<h1>A puzzle a day, to build a picture of error correction and decoding</h1>
<p class="standfirst">Each puzzle takes 15–20 minutes with pen and paper, and each introduces one new idea.
Hints open one at a time, and the solution appears after the last hint.</p>
<section class="today">
<p class="label">Today</p>
<p class="today-title"><a href="{latest.slug}">{MD.renderInline(latest.title)}</a></p>
<p class="muted">{latest.dateline}. {html.escape(latest.arc)}. New idea: {MD.renderInline(latest.new_idea)}.</p>
</section>
<section class="all">
{chr(10).join(items)}
{upcoming}
</section>"""
    return page(SITE_TITLE, today.strftime("%A ") + str(today.day) + today.strftime(" %B"), main)


# ---------------------------------------------------------------- build

def build(out: Path, today: dt.date | None) -> list[Puzzle]:
    puzzles = sorted((load(p) for p in (ROOT / "puzzles").glob("2026-12-*.md")), key=lambda p: p.date)
    published = [p for p in puzzles if today is None or p.date <= today]
    if not published:
        sys.exit("nothing to publish yet")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "site", out)
    temml_css = (ROOT / "node_modules/temml/dist/Temml-STIX2.css").read_text()
    temml_css = re.sub(r"@font-face\s*{[^}]*}", "", temml_css, count=1)
    (out / "temml.css").write_text(temml_css)

    pages = {}
    for i, pz in enumerate(published):
        prev = published[i - 1] if i else None
        nxt = published[i + 1] if i + 1 < len(published) else None
        pages[pz.slug] = puzzle_page(pz, prev, nxt)
    shown_today = today or published[-1].date
    pages["index.html"] = index_page(published, len(puzzles), shown_today)
    pages["404.html"] = page(SITE_TITLE, "", '<div class="masthead"></div>\n<h1>This puzzle is not out yet</h1>\n'
                             '<p>Puzzles appear one a day. <a href="./">See the puzzles so far.</a></p>')
    mathml = MATH.convert()
    for name, text in pages.items():
        (out / name).write_text(MATH.fill(text, mathml), encoding="utf8")
    return published


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "_site")
    ap.add_argument("--today", type=dt.date.fromisoformat, default=None)
    ap.add_argument("--all", action="store_true", help="publish every puzzle (local preview)")
    args = ap.parse_args()
    today = None if args.all else (args.today or dt.datetime.now(TZ).date())
    published = build(args.out, today)
    print(f"built {len(published)} puzzles (days {published[0].day}–{published[-1].day}) into {args.out}")


if __name__ == "__main__":
    main()
