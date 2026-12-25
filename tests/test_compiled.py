import runpy
from pathlib import Path


def test_compiled_code_is_made_anew_when_what_it_calls_changes():
    marks = runpy.run_path(str(Path(__file__).parents[1] / "scripts/compiled_with.py"))
    assert all(marks["has"](f) == marks["want"](f) for f in marks["WITH"]), "run scripts/compiled_with.py"
