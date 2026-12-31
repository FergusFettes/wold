import io
import runpy
import zipfile
from pathlib import Path

import pytest

GET = runpy.run_path(str(Path(__file__).parents[1] / "experiments/rivers_abroad_get.py"))
NAME = GET["PACKS"]["CAMELS-DE"]["name"]
HEAD = "date,discharge_vol_obs,discharge_spec_obs,water_level_obs,precipitation_mean,temperature_min,temperature_mean,temperature_max,humidity_mean,radiation_global_mean\n"


@pytest.fixture
def made_up(tmp_path):
    """Six basins, one for each way of being shut and two in build. Their flow is 777, so that it is known if it gets out."""
    split = tmp_path / "split.csv"
    rows = [("CAMELS-DE", "B1", "yes", "build"), ("CAMELS-DE", "B2", "yes", "build"), ("CAMELS-DE", "T1", "yes", "test"), ("CAMELS-DE", "S1", "yes", "sealed"), ("CAMELS-DE", "U1", "no", "undealt"),
            ("CAMELS-DE", "N1", "no", "build"), ("CAMELS-DK", "K1", "yes", "build")]
    split.write_text("set,gauge_id,use,part\n" + "".join(",".join(r) + "\n" for r in rows))
    with zipfile.ZipFile(tmp_path / "pack.zip", "w") as z:
        for _, i, *_ in rows:
            z.writestr(NAME.format(i), HEAD + "2001-01-01,777,777,777,2,0,1,3,80,50\n2001-01-02,,,,4,0,3,3,90,70\n2001-02-01,777,777,777,,0,3,3,90,70\n")
    return zipfile.ZipFile(tmp_path / "pack.zip"), split


class Untouched:
    def open(self, name):
        raise AssertionError(f"{name} was opened")


@pytest.mark.parametrize("shut", ["T1", "S1", "U1", "N1", "K1", "nobody"])
@pytest.mark.parametrize("kind", ["weather", "flow"])
def test_a_basin_outside_build_is_refused_before_anything_is_opened(made_up, shut, kind):
    with pytest.raises(PermissionError, match=shut):
        list(GET["take"](Untouched(), "CAMELS-DE", kind, ["B1", shut], made_up[1], go=True))


def test_only_used_build_basins_of_the_pack_are_named(made_up):
    assert GET["build"](made_up[1], "CAMELS-DE") == {"B1", "B2"}


def test_flow_is_shut_without_a_go(made_up):
    with pytest.raises(PermissionError, match="GO"):
        list(GET["take"](Untouched(), "CAMELS-DE", "flow", ["B1"], made_up[1]))


def test_weather_comes_out_without_the_flow_beside_it(made_up):
    got = dict(GET["take"](*[made_up[0], "CAMELS-DE", "weather", ["B1", "B2"], made_up[1]]))
    assert got["B1"] == {"2001-01": [2, 3.0, 0.0, 2.0, 3.0, 85.0, 60.0]}
    assert "777" not in str(got)


def test_flow_after_the_go(made_up):
    assert dict(GET["take"](made_up[0], "CAMELS-DE", "flow", ["B1"], made_up[1], go=True)) == {"B1": {"2001-01": [1, 777.0], "2001-02": [1, 777.0]}}


def test_no_wanted_column_is_a_flow():
    for p in GET["PACKS"].values():
        assert not any(k in c.lower() for c in p["weather"] for k in ("discharge", "level", "q", "flow", "dkm"))


def test_side_by_side_takes_every_build_basin_once_and_no_other(made_up, tmp_path, monkeypatch, capsys):
    main = GET["main"].__globals__
    pack = (tmp_path / "pack.zip").read_bytes()
    monkeypatch.setitem(main, "Far", lambda url: io.BytesIO(pack))
    monkeypatch.setitem(main, "TO", tmp_path)
    monkeypatch.setitem(main, "PACKS", {k: v | {"name": NAME, "weather": v["weather"] if k == "CAMELS-DE" else ["precipitation_mean"]} for k, v in GET["PACKS"].items()})
    GET["main"]("weather", made_up[1], False)
    german = (tmp_path / "camels-de_weather_build.csv").read_text().splitlines()
    assert [r.split(",")[0] for r in german[1:]] == ["B1", "B2"]
    assert "777" not in "".join(german)
    with pytest.raises(PermissionError, match="GO"):
        GET["main"]("flow", made_up[1], False)
