from pathlib import Path

from wold import provenance


def test_everything_that_runs_has_a_record():
    assert not {k: v for k, v in provenance.missing().items() if v}


def test_the_papers_tables_are_the_codes(tmp_path):
    provenance.write(tmp_path)
    for f in tmp_path.iterdir():
        assert f.read_text() == (Path(__file__).parents[1] / "paper" / "tables" / f.name).read_text(), f"{f.name}: run `wold provenance paper/tables`"
