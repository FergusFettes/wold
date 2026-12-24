import collections
from pathlib import Path

import wold


def test_no_source_is_entered_twice():
    lines = (Path(wold.__file__).parent / "sources/registry.yaml").read_text().splitlines()
    keys = collections.Counter(line for line in lines if line.startswith("  ") and line[2] not in " -#" and line.endswith(":"))
    assert [k for k, n in keys.items() if n > 1] == []
