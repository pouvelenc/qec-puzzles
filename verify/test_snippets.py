"""Run every "Check in bplab" snippet. Needs bplab, so it is skipped in CI."""
import re
from pathlib import Path

import pytest

pytest.importorskip("bplab")
import matplotlib  # noqa: E402

matplotlib.use("Agg")

PUZZLES = sorted((Path(__file__).resolve().parents[1] / "puzzles").glob("*.md"))


@pytest.mark.parametrize("path", PUZZLES, ids=[p.stem for p in PUZZLES])
def test_snippet(path, capsys):
    text = path.read_text()
    m = re.search(r"^## Check in bplab\n(.*)", text, re.S | re.M)
    if not m:
        pytest.skip("no snippet")
    code = "\n".join(re.findall(r"```python\n(.*?)```", m.group(1), re.S))
    exec(compile(code, str(path), "exec"), {})
    print(capsys.readouterr().out)
