import re
import runpy
import sys
from pathlib import Path

from wold import provenance

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
PAPER = runpy.run_path(str(ROOT / "scripts" / "paper.py"))
RENDER = runpy.run_path(str(ROOT / "scripts" / "render_paper.py"))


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


def test_the_report_by_itself_points_nowhere_else():
    text = PAPER["build"](main=True)
    assert not re.findall(r"\]\((?!https?:|figures/|#)[^)]+\)", text)  # links to files that a PDF does not have beside it
    assert "supplement-only" not in text and "{{" not in text
    assert not [m for m in re.findall(r"\b[Aa]ppendi(?:x|ces) [A-E][^.;,)]{0,40}", text) if "of the methods supplement" not in m]
    held = set(re.findall(r"^#+ (\d+\.\d+(?:\.\d+)?)", text, re.M))
    for m in re.finditer(r"(.{0,24})\bsections? (\d+\.\d+(?:\.\d+)?)", text):
        assert m[2] in held or "supplement," in m[1], m[0]


def test_references_are_whole_and_reach_the_bibliography():
    rows, bib = PAPER["works"](), RENDER["bibliography"]()
    assert bib.count("  doi = {") == sum(r["doi_or_address"].startswith("10.") for r in rows)
    assert bib.count("@") == len(rows) == len({r["cited_as"] for r in rows})
    for r in rows:
        assert r["doi_or_address"].startswith(("10.", "http")) or r["doi_or_address"] in ("none given", "not confirmed"), r["cited_as"]
        assert re.fullmatch(r"\d{4}|not confirmed", r["year"]), r["cited_as"]
        assert not re.search(r"\b(and )?others\b|et al", r["authors"]), r["cited_as"]


def test_plain_words_for_the_frozen_scores_still_find_them():
    frozen = (ROOT / "checks/freeze.yaml").read_text()
    assert not [k for k in PAPER["PLAIN"] if k not in frozen]


def test_file_names_go_to_footnotes_in_the_pdf():
    notes = RENDER["footnotes"]
    assert notes("Rivers fit (`experiments/a.yaml`, `GAP 7`).") == "Rivers fit.^[Record: `experiments/a.yaml`. See gap 7 in the gap register.]"
    assert notes("Banks flood (Nixon 1959, p. 162; `GAP 7`).") == "Banks flood (Nixon 1959, p. 162).^[See gap 7 in the gap register.]"
    for same in ("| a (`experiments/a.yaml`) |", "A rule (rule `slope`).", "*Figure 1. Numbers (`GAP 7`).*"):
        assert notes(same) == same
