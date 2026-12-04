# QEC puzzles

One puzzle a day through December 2026, to build an intuitive picture of quantum error correction and decoding. Each puzzle introduces one idea, takes 15–20 minutes with pen and paper, and comes with three graded hints, a worked solution and an optional check in bplab, a BP-decoding research library.

The site is at <https://pouvelenc.github.io/qec-puzzles/>. A GitHub Action rebuilds it every night at midnight, Swedish time, and publishes only the puzzles whose date has come.

## Layout

| Path | Contents |
|---|---|
| `puzzles/2026-12-DD.md` | one puzzle per day: front matter, puzzle, three hints, solution, afterwards question, bplab check |
| `figures/` | the SVG figures, drawn in Python with CSS classes only |
| `verify/` | tests that check every number and claim stated in the puzzles and solutions |
| `site/` | style sheet and fonts |
| `build.py` | the date-gated static build |
| `tools/` | TeX to MathML (Temml), font conversion, snippet runner |

## Build locally

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && npm ci
.venv/bin/python -m pytest -q verify            # check the answers
.venv/bin/python build.py --all --out _preview  # every puzzle, for a preview
.venv/bin/python build.py --today 2026-12-10    # as the site will look on 10 December
```

The bplab snippets run with `python tools/run_snippets.py puzzles/*.md` in an environment that has bplab installed.

## Design

The pages follow the Kann visual profile: text in Redaction, maths in STIX Two Math (rendered to MathML at build time by Temml), code in Fira Mono, grey structure and a single vermillion accent for the one thing to look at. Hints open one at a time, using CSS only.

## Licences

Code and text: MIT. Fonts: SIL Open Font License 1.1 (Redaction, STIX Two, Fira Mono); see `site/fonts/`.
