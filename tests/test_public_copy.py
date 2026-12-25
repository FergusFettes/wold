"""What may go into the public copy (scripts/public.yaml). This file stays out of it, as it holds the words."""

import runpy
from pathlib import Path

import numpy as np
import pytest

copy = runpy.run_path(str(Path(__file__).parents[1] / "scripts/public_copy.py"))
ROOT = copy["ROOT"]


def read(f: str) -> bytes:
    return (ROOT / f).read_bytes()


def test_nothing_on_the_list_may_not_be_shown():
    r, files = copy["rules"](), copy["tracked"]()
    chosen = copy["named"](files, r["in"]) - copy["named"](files, r["waits"])
    assert copy["settled"](copy["faults"](chosen, files, r, read), r) == []


@pytest.mark.parametrize("path,text", [
    ("paper/methods.md", "looked for in 2,531 pits"), ("src/wold/a.py", "# National Soil Inventory"), ("experiments/a.yaml", "see pits_gley.yaml"), ("docs/a.md", "NSI pits"), ("src/wold/a.py", "finds gleyed pits as well"),
    ("experiments/a.py", "hadcm3_raw is 2 K colder"), ("paper/a.md", "by trace_ii"), ("experiments/a.yaml", "trace21k"), ("checks/a.yaml", "river_gauges_sealed.csv"),
    ("tests/a.py", "/Users/ann/x"), ("README.md", "tree-lib/reports"), ("LICENSE", "fergus@example.org")])  # fmt: skip
def test_a_word_that_may_not_be_shown_is_found(path, text):
    assert copy["faults_in"](path, text.encode())


@pytest.mark.parametrize("path,text", [("src/wold/a.py", 'MODELS = ("trace_ii",)'), ("checks/a.py", 'name + "_sealed.csv"'), ("paper/a.md", "UNSIGNED, inside, 12,531 squares")])
def test_code_that_reads_a_source_and_plain_words_pass(path, text):
    assert not copy["faults_in"](path, text.encode())


def test_every_word_on_a_line_is_told():
    assert len(copy["faults_in"]("paper/a.md", b"by trace_ii, by LandIS")) == 2


def test_rows_kept_for_a_test_are_found(tmp_path):
    assert copy["faults_in"]("checks/data/a.csv", b"id,part\n1,build\n2,sealed\n")
    assert not copy["faults_in"]("checks/data/a.csv", b"id,part\n1,build\n")
    for parts, bad in (([1, 1], False), ([1, 2], True), (["build", "test"], True)):
        np.savez(tmp_path / "a.npz", part=np.array(parts))
        assert bool(copy["faults_in"]("a.npz", (tmp_path / "a.npz").read_bytes())) == bad


def test_what_never_goes_does_not_go():
    r, files = copy["rules"](), copy["tracked"]()
    never = copy["named"](files, r["never"])
    assert any(f.startswith("paper/private/") for f in never)
    assert any("may never go" in f for f in copy["faults"](set(sorted(never)[:1]), files, r, read))
