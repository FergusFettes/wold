import re
import runpy
from pathlib import Path

from wold import provenance

ROOT = Path(__file__).parents[1]
PAPER = runpy.run_path(str(ROOT / "scripts" / "paper.py"))


def test_everything_that_runs_has_a_record():
    assert not {k: v for k, v in provenance.missing().items() if v}


def test_the_papers_tables_are_the_codes(tmp_path):
    provenance.write(tmp_path, tables=PAPER["report_tables"]())
    for f in tmp_path.iterdir():
        assert f.read_text() == (Path(__file__).parents[1] / "paper" / "tables" / f.name).read_text(), f"{f.name}: run `wold provenance paper/tables`"


def test_the_paper_is_built_and_every_gap_is_logged():
    root = ROOT
    text = (root / "paper" / "methods.md").read_text()
    assert PAPER["build"]() == text, "run scripts/paper.py"
    used, logged = (set(re.findall(r"GAP (\d+)", t)) for t in (text, (root / "paper" / "gaps.md").read_text()))
    assert used == logged
    if (root / "scripts/public.yaml").exists():
        for script in set(re.findall(r"experiments/[a-z_]+\.(?:py|sh|yaml)", text)):
            assert (root / script).exists(), script


def test_every_module_is_walked_or_says_why_not():
    root = Path(provenance.__file__).parents[1]
    here = {".".join(p.relative_to(root).with_suffix("").parts).removesuffix(".__init__") for p in root.rglob("*.py")} - {"__init__"}
    assert here == set(provenance.MODULES) | set(provenance.NO_RULES) and not set(provenance.MODULES) & set(provenance.NO_RULES)
