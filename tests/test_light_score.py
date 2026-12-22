"""The light score on made-up stands."""

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "experiments" / "light_score.py"
spec = importlib.util.spec_from_file_location("light_score", SCRIPT)
ls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ls)


def stand(
    study,
    light,
    species="Fagus sylvatica",
    ba=30,
    stems="",
    dbh="",
    method="m",
    left_out="",
    name="s",
):
    return dict(study=study, stand=name, main_species=species, basal_area_m2_ha=str(ba), stems_ha=str(stems),
                mean_dbh_cm=str(dbh), method=method, light_pct=str(light), left_out=left_out)  # fmt: skip


def flat(share):
    def f(taxon, ba, dbh):
        if taxon == "yew":
            raise KeyError(taxon)
        return share

    return f


def test_big_study_counts_once_and_methods_are_averaged_first():
    rows = (
        [stand("a", 10)] * 50
        + [stand("b", 20, method="x")] * 3
        + [stand("b", 40, method="y")]
    )
    s = ls.score(rows, [], flat(0.1), flat(0.2))["cases"]["main, 25 cm where missing"]
    assert s["old"]["error"] == pytest.approx((0 + (math.log(2) + math.log(4)) / 2) / 2)
    assert s["new"]["error"] == pytest.approx((math.log(2) + (0 + math.log(2)) / 2) / 2)
    assert s["new"]["bias"] == pytest.approx((math.log(2) + (0 - math.log(2)) / 2) / 2)


def test_better_everywhere_wins_and_swapping_names_swaps_the_winner():
    rows = [stand("a", 10), stand("b", 12)]
    assert ls.score(rows, [], flat(0.5), flat(0.11))["decision"] == "new"
    assert ls.score(rows, [], flat(0.11), flat(0.5))["decision"] == "old"
    assert ls.score(rows, [], flat(0.5), flat(0.5))["decision"] == "draw"


def test_studies_that_disagree_are_a_draw():
    rows = [stand("a", 10), stand("b", 40)]
    r = ls.score(rows, [], flat(0.5), flat(0.12))
    c = r["cases"]["main, 25 cm where missing"]
    assert c["new"]["error"] < 0.95 * c["old"]["error"] and r["decision"] == "draw"


def test_within_five_percent_is_a_draw():
    def s(e):
        return dict(error=e, studies={"a": dict(error=e)})

    assert ls.verdict(s(1.0), s(0.96)) == ls.verdict(s(1.0), s(1.04)) == "draw"
    assert ls.verdict(s(1.0), s(0.94)) == "new" and ls.verdict(s(0.94), s(1.0)) == "old"


def test_winner_that_hangs_on_the_assumed_size_is_a_draw():
    rows = [stand("a", 10)]
    by_size = lambda taxon, ba, dbh: 0.1 if dbh <= 25 else 0.9  # noqa: E731
    r = ls.score(rows, [], flat(0.3), by_size)
    assert (
        r["cases"]["main, 25 cm where missing"]["verdict"] == "new"
        and r["decision"] == "draw"
    )
    found = ls.score(rows, [], flat(0.3), by_size, {("a", "s"): 22.0})
    assert found["decision"] == "new" and len(found["cases"]) == 2


def test_thin_plots_that_change_the_winner_make_a_draw():
    thin = [stand("a", 90, ba=5, left_out="not closed")] * 9
    others = [
        stand("a", 90, ba=5, left_out="no method"),
        stand("z", 90, ba=5, left_out="not closed"),
    ]
    r = ls.score([stand("a", 10)], thin + others, flat(0.8), flat(0.1))
    assert (
        r["cases"]["main, 25 cm where missing"]["verdict"] == "new"
        and r["decision"] == "draw"
    )
    assert r["cases"]["thin plots back, 25 cm where missing"]["stands"] == 10


def test_size_is_implied_by_basal_area_and_stems_with_the_printed_one_beside():
    seen = []

    def f(taxon, ba, dbh):
        seen.append(dbh)
        return 0.1

    r = ls.score(
        [stand("a", 10, ba=math.pi * 0.15**2 * 400, stems=400, dbh=20)], [], f, f
    )
    assert {round(x, 6) for x in seen} == {
        25.0,
        30.0,
        20.0,
    }  # 25 is only the check that the taxon is known
    assert len(r["cases"]) == 2


def test_unscored_stands_are_listed_for_both():
    rows = [stand("a", 10), stand("a", 10, species="Abies alba"), stand("a", 10, ba=""),
            stand("a", 10, species="Taxus baccata")]  # fmt: skip
    r = ls.score(rows, [], flat(0.2), flat(0.1))
    assert [x["why"].split()[-1] for x in r["listed"]] == ["taxon", "area", "taxon"]
    with pytest.raises(ValueError):
        ls.score([stand("a", 10)], [], flat(20.0), flat(0.1))


def test_command_runs_once_only(tmp_path):
    rows = [stand("a", 10), stand("b", 12, left_out="")]
    for name in ("stands.csv", "left.csv"):
        with open(tmp_path / name, "w", newline="") as f:
            w = ls.csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows if name == "stands.csv" else [])
    (tmp_path / "f.py").write_text(
        "old = lambda t, b, d: 0.5\nnew = lambda t, b, d: 0.1\n"
    )
    cmd = [
        sys.executable,
        str(SCRIPT),
        "stands.csv",
        "left.csv",
        "f.py",
        "--old",
        "old",
        "--new",
        "new",
        "--out",
        "r.json",
    ]
    first = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert first.returncode == 0 and "decision: new" in first.stdout
    assert subprocess.run(cmd, cwd=tmp_path, capture_output=True).returncode != 0
