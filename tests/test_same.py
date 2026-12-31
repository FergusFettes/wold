import json
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SAME = Path(__file__).parents[1] / "scripts/same.py"


def test_a_missing_input_is_named_and_neither_compared_nor_written(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WOLD_OUT", str(tmp_path / "none"))
    monkeypatch.setenv("WOLD_RAW_PATH", str(tmp_path / "none"))
    monkeypatch.chdir(tmp_path)
    same = runpy.run_path(str(SAME))
    pieces = ["climates", "cut", "peat", "site"]
    assert all(set(same["work"](k)[1]) == {"missing"} for k in pieces)

    kept = tmp_path / "same.json"
    kept.write_text(json.dumps({}))
    main = same["main"]
    main.__globals__.update(KEPT=kept, ProcessPoolExecutor=ThreadPoolExecutor)
    for more, said in ([], 1), (["--write"], "nothing written: site could not be worked out"):
        monkeypatch.setattr(sys, "argv", ["same.py", "site", *more])
        with pytest.raises(SystemExit) as end:
            main()
        assert end.value.code == said and "INPUT MISSING" in (told := capsys.readouterr().out) and "DIFFER" not in told
    assert json.loads(kept.read_text()) == {}
