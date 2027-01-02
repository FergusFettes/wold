"""Numba keeps a compiled function until its own file changes, and does not see a change in what that file imports. So `engine/water.py` and `engine/core.py` carry a mark of what
they are compiled with, and a changed mark changes the file. Run after any change to `engine/params.py`, `engine/days.py` or `engine/water.py`; tests/test_compiled.py asks for it.

uv run python scripts/compiled_with.py"""

import hashlib
import re
from pathlib import Path

ENGINE = Path(__file__).parents[1] / "src/wold/engine"
WITH = {"water.py": ("params.py", "days.py"), "core.py": ("params.py", "water.py")}  # in this order: core's mark takes in water's
MARK = re.compile(r'^_COMPILED_WITH = "(\w*)"', re.M)


def want(name: str) -> str:
    return hashlib.sha256(b"".join((ENGINE / f).read_bytes() for f in WITH[name])).hexdigest()[:12]


def has(name: str) -> str:
    return MARK.search((ENGINE / name).read_text())[1]


if __name__ == "__main__":
    for name in WITH:
        p = ENGINE / name
        p.write_text(MARK.sub(f'_COMPILED_WITH = "{want(name)}"', p.read_text()))
