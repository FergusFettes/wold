import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wold import cards

HEAD = 'CHECK = dict(id="{i}", mark="m", data=[], licence="none", kind="{kind}", expected="e", levels=["full"], minutes={minutes}{more})\n'
LIST = '0:\n  title: T\n  checks:\n' + "".join(f'    "0.{k}": {{title: "check {k}", for: GP, when: now}}\n' for k in range(1, 9))


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "cards.yaml").write_text(LIST)
    git = lambda *a: subprocess.run(["git", "-C", tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)  # noqa: E731
    git("init", "-q")

    def add(i, body, kind="open", minutes=1, more="", commit=False):
        (tmp_path / f"c{i.replace('.', '_')}_x.py").write_text(HEAD.format(i=i, kind=kind, minutes=minutes, more=more) + f"def run(level, data):\n    {body}\n")
        if commit:
            git("add", "-A")
            git("commit", "-qm", "c")

    return tmp_path, add


def test_states(folder, capsys):
    root, add = folder
    add("0.1", "import numpy as np; return dict(value=np.float32(1), passed=np.bool_(True), baseline=2.0)")
    add("0.2", "return dict(value=3.0, passed=True, baseline=2.0)")
    add("0.3", "data.file('none.csv')")
    add("0.4", "1 / 0")
    add("0.5", "return dict(value=1.0, passed=None)", kind="look")
    add("0.6", "return dict(value=1.0, passed=True)", kind="split", more=', parts=["sealed"]')
    add("0.7", "return dict(value=1.0, passed=True)", minutes=5)
    assert cards.cards(root) == 1
    text = capsys.readouterr().out
    got = {ln.split()[0]: ln[8:16].strip() for ln in text.splitlines() if ln.startswith("  0.")}
    assert got == {"0.1": "PASS", "0.2": "PART", "0.3": "NOT RUN", "0.4": "BROKEN", "0.5": "REPORT", "0.6": "SHUT", "0.7": "NOT RUN"}
    assert "no check yet: 0.8" in text and "ZeroDivisionError" in text
    assert sorted(p.name for p in (root / "results").iterdir()) == ["0.1.jsonl", "0.2.jsonl", "0.5.jsonl"]


def test_build_halves_alone_open_no_test(folder, capsys):
    root, add = folder
    add("0.6", "assert data.part == 'build'; return dict(value=1.0, passed=True)", kind="split", more=', parts=["build", "test", "sealed"]')
    add("0.1", "return dict(value=1.0, passed=True)")
    assert cards.cards(root, build=True) == 0 and not (root / "results/looks.txt").exists()
    assert "only build halves" in capsys.readouterr().out and len(cards.results(root, "0.6")) == len(cards.results(root, "0.1")) == 1


def test_results_are_added_never_rewritten_and_looks_are_counted(folder, capsys):
    root, add = folder
    more = ', parts=["build", "test"]'
    body = "return dict(value={'build': 0.5, 'test': %s}[data.part], passed=%s)"
    add("0.6", body % (1.0, True), kind="split", more=more)
    assert cards.cards(root) == 0
    first = (root / "results/0.6.jsonl").read_text()
    add("0.6", body % (1.0, True), kind="split", more=more, commit=True)
    cards.cards(root)
    assert (root / "results/0.6.jsonl").read_text() == first and len(cards.results(root, "0.6")) == 2
    add("0.6", body % (2.0, False), kind="split", more=more)
    capsys.readouterr()
    cards.cards(root, save=False)
    text = capsys.readouterr().out
    assert "0.6 full test: FAIL, WORSE, was 1" in text and "looked at 2 times" in text and (root / "results/0.6.jsonl").read_text() == first
    cards.cards(root)
    assert (root / "results/0.6.jsonl").read_text().startswith(first) and len(cards.results(root, "0.6")) == 4


def test_deal_keeps_whole_places_and_seals_only_when_there_are_enough():
    many, few = cards.deal(range(200), "a"), cards.deal(range(20), "a")
    count = lambda d: [sum(v == p for v in d.values()) for p in cards.PARTS]  # noqa: E731
    assert count(many) == [90, 90, 20] and count(few) == [10, 10, 0]
    assert many == cards.deal(reversed(range(200)), "a") != cards.deal(range(200), "b")


def test_the_real_checks_load_and_are_listed():
    root = cards.Path(__file__).parents[1] / "checks"
    listed = {i for c in cards.yaml.safe_load((root / "cards.yaml").read_text()).values() for i in c["checks"]}
    assert {cards.load(p).CHECK["id"] for p in root.glob("c*_*.py")} <= listed


def test_wells_are_measured_from_the_stream_the_engine_drains_to(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "checks")
    from c2_4_water_table import over_stream

    d = {"cell_height": np.array([100.0]), "area": np.array([[0.25, 0.75]]), "height": np.array([[0.0, 20.0]])}
    assert over_stream(d, np.array([95.0])) == pytest.approx([10.0])  # the stream lies at 85 m


def test_a_well_measured_from_a_mapped_river_has_a_sloped_table_at_its_height_over_that_river(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "checks")
    import c2_4_water_table as c24

    (tmp_path / "wells.csv").write_text("id,part,datum\na,build,54\n")
    (tmp_path / "wells_place.csv").write_text("id,over_river_m\na,2\n")
    np.savez(tmp_path / "wells.npz", id=np.array(["a"]), habitats=np.array(["x"]), years=np.arange(3), cell_height=np.array([54.0]), area=np.ones((1, 1)), height=np.full((1, 1), 4.0), level=np.full((1, 2, 12), 53.0))
    monkeypatch.setattr(c24, "modelled", lambda d, height, **how: np.broadcast_to((height / 2)[:, None, None], (1, 2, 12)))  # a store half full: the table halfway up
    data = SimpleNamespace(part="build", file=lambda name: tmp_path / name)
    for mapped, deep in ((False, 2.0), (True, 1.0)):
        assert c24.compare(data, True, "sloped", mapped)[2] == pytest.approx(np.full((1, 2), deep))


def test_a_check_set_aside_is_shown_with_its_reason_and_not_run(folder, capsys):
    root, add = folder
    (root / "cards.yaml").write_text("0:\n  title: T\n  checks:\n    '0.1': {title: a, for: G, when: now, parked: no data yet}\n    '0.2': {title: b, for: G, when: now, void: the survey was wrong}\n")
    add("0.2", "1 / 0")
    assert cards.cards(root) == 0
    text = capsys.readouterr().out
    assert "PARKED" in text and "no data yet" in text and "VOID" in text and "the survey was wrong" in text
    assert "PARKED 1, VOID 1" in text and "no check yet" not in text and not (root / "results").exists()
