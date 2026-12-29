"""The command line, on the made-up maps."""

import pytest
from conftest import BOX

from wold.cli import main
from wold.sources import Raw
from wold.store import load_manifest


@pytest.fixture
def here(raw, tmp_path, monkeypatch):
    monkeypatch.setattr(Raw, "default", classmethod(lambda cls, **kw: cls(raw.dirs, raw.registry, **kw)))  # made-up maps have no recorded checksums
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_a_cut_is_told_everything_and_can_be_cut_again(here, capsys):
    main(["cut", "--bbox", *(str(v) for v in BOX.bounds), "--res", str(BOX.res), "--habitats", "mosaic", "--water", "natural", "--heights", "ground", "--follow", "terrain", "--beds", "pixel", "--width-rule", "rhs",
          "--bank-scour", "0.02", "--floodplain-flood-days", "3", "--block", "5", "--use", "soil=", "--split", "scratch", "--no-download", "--out", "a"])  # fmt: skip
    said = load_manifest("a", "open")["call"]
    assert {k: said[k] for k in ("water", "heights", "follow", "beds", "block", "by_basin")} == {"water": "natural", "heights": "ground", "follow": "terrain", "beds": "pixel", "block": 5, "by_basin": True}
    assert said["width_rule"] == "rhs"
    assert said["bank"] == {"scour": 0.02, "floodplain_flood_days": 3.0} and said["use"] == {"soil": []}
    main(["recut", "a", "--out", "b", "--split", "scratch", "--no-download"])
    assert "the same, block for block" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="already holds a store"):
        main(["recut", "a", "--out", "b", "--split", "scratch", "--no-download"])


def test_raw_maps_are_listed_with_how_they_are_had(here, capsys):
    with pytest.raises(SystemExit) as e:
        main(["raw"])
    told = capsys.readouterr().out
    assert e.value.code == 0 and "wold raw os_vmd" in told and "by hand: CEDA asks for a free account" in told
    with pytest.raises(SystemExit) as e:
        main(["raw", "hadukgrid", "nothing_such"])
    assert e.value.code == 1 and "no source nothing_such" in capsys.readouterr().err


def test_each_command_answers(here, capsys):
    main(["sources"])
    assert "os_terrain50" in capsys.readouterr().out
    main(["provenance", "tables"])
    assert (here / "tables" / "rules.md").exists()
    with pytest.raises(SystemExit, match="wold peat run"):
        main(["peat"])
