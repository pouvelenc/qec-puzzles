"""Run the bplab snippets of the given puzzles and show their output (needs bplab).

    ~/Desktop/QEC/venv/bin/python tools/run_snippets.py puzzles/2026-12-0[1-4].md
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

for path in map(Path, sys.argv[1:]):
    text = path.read_text()
    m = re.search(r"^## Check in bplab\n(.*)", text, re.S | re.M)
    if not m:
        continue
    code = "\n".join(re.findall(r"```python\n(.*?)```", m.group(1), re.S))
    print(f"--- {path.stem}")
    exec(compile(code, str(path), "exec"), {})
