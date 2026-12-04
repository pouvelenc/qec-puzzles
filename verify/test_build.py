"""The build publishes exactly the puzzles whose date has come."""
import datetime as dt
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(tmp_path, today):
    out = tmp_path / today
    subprocess.run([sys.executable, str(ROOT / "build.py"), "--today", today, "--out", str(out)],
                   check=True, capture_output=True)
    return out


def test_gating(tmp_path):
    out = build(tmp_path, "2026-12-04")
    assert sorted(p.name for p in out.glob("day-*.html")) == [f"day-{d:02d}.html" for d in range(1, 5)]
    index = (out / "index.html").read_text()
    assert "day-04.html" in index and "day-05.html" not in index
    assert "\x00" not in index and "<math" in index


def test_every_puzzle_builds(tmp_path):
    puzzles = sorted((ROOT / "puzzles").glob("2026-12-*.md"))
    out = build(tmp_path, puzzles[-1].stem)
    for p in puzzles:
        day = (dt.date.fromisoformat(p.stem) - dt.date(2026, 12, 1)).days + 1
        html = (out / f"day-{day:02d}.html").read_text()
        assert "\x00" not in html and "FIGURE" not in html
        assert html.count('<details class="hint">') == 3
