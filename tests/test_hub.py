"""A release folder: what goes in, what each check catches, and the door that stays shut. Nothing here reaches the network."""

import json
import re
import shutil
import sys
from dataclasses import replace

import numpy as np
import pytest
import yaml

from wold import licence, release
from wold.sources import load_registry, sha256

COMMIT = "0" * 40


@pytest.fixture(scope="module")
def made(store, tmp_path_factory):
    return release.build([release.from_store(store[0], "natural", COMMIT)], tmp_path_factory.mktemp("hub") / "out")["open"]


@pytest.fixture
def folder(made, tmp_path):
    return shutil.copytree(made, tmp_path / "open")


def table(tmp_path, sources=("os_terrain50",), extra=None, text="cell,t\n1,2\n", name="run"):
    root = tmp_path / name
    root.mkdir()
    (root / "a.csv").write_text(text)
    about = {"name": name, "title": "A run", "made": {"package": "palimpsest", "version": "0", "commit": COMMIT}, "fields": {"t": {"units": "m", "missing": "none", "note": "height"}},
             "files": [{"path": "a.csv", "fields": ["t"], "sources": list(sources)}], "holds": ["A table."], "how": [], "guessed": [], "faults": [], "not_for": [], "try": "print(open('run/a.csv').read())"}  # fmt: skip
    (root / "release.yaml").write_text(yaml.safe_dump(about | ({"sources": extra} if extra else {})))
    return release.from_folder(root)


def rewrite(folder, name, change):
    """Change a file and the manifest's checksum of it, as a careless hand would."""
    path = folder / name
    path.write_text(change(path.read_text()))
    m = json.loads((folder / "release.json").read_text())
    for f in m["files"]:
        if f["path"] == name:
            f |= {"sha256": sha256(path), "bytes": path.stat().st_size}
    (folder / "release.json").write_text(json.dumps(m))


def add(folder, name, text, sources=("os_terrain50",)):
    (folder / name).write_text(text)
    m = json.loads((folder / "release.json").read_text())
    m["files"].append({"path": name, "sha256": sha256(folder / name), "bytes": len(text), "sources": list(sources), "fields": [], "crs": None, "res": None, "bounds": None})
    (folder / "release.json").write_text(json.dumps(m))


def found(folder, what, closed=frozenset()):
    bad = release.check(folder, closed, fresh=False)
    assert any(re.search(what, b) for b in bad), bad


def test_a_good_folder_passes_and_is_the_same_again(store, made, tmp_path):
    assert release.check(made, fresh=False) == []
    again = release.build([release.from_store(store[0], "natural", COMMIT)], tmp_path / "again")["open"]
    files = {p.relative_to(made): p.read_bytes() for p in made.rglob("*") if p.is_file()}
    assert files == {p.relative_to(again): p.read_bytes() for p in again.rglob("*") if p.is_file()}
    m = release.read(made)
    assert {f["path"] for f in m["files"]} | {"release.json"} == {str(p) for p in files}
    tile = next(f for f in m["files"] if f["path"].endswith(".tif"))
    assert tile["bounds"] and tile["res"] == 1000 and tile["sources"] and m["fields"]["natural"]["elevation"]["units"] == "m" and m["made"]["natural"]["commit"] == COMMIT


def test_the_cards_own_lines_are_run(folder):
    rewrite(folder, "README.md", lambda t: re.sub(r"```python\n.*?```", "```python\nraise SystemExit('shut')\n```", t, flags=re.S))
    assert "shut" in release._opens(folder, (folder / "README.md").read_text())[0]
    assert "no lines" in release._opens(folder, "nothing")[0]


def test_a_changed_a_lost_and_a_stray_file(folder):
    tif = next(folder.rglob("*.tif"))
    tif.write_bytes(tif.read_bytes() + b"x")
    found(folder, "not as they were published")
    with pytest.raises(release.ReleaseError):
        release.read(folder)
    (folder / "natural/stray.csv").write_text("a\n1\n")
    found(folder, "does not name: natural/stray.csv")


@pytest.mark.parametrize("words,what", [
    ("/Users/someone/x", "home folder"), ("write to a.person@example.org", "personal name or address"), ("hf_" + "a" * 30, "key or a token"), ("token = 0123456789abcdef", "key or a token")])
def test_private_words(folder, words, what):
    rewrite(folder, "README.md", lambda t: t + words)
    found(folder, what)


def test_the_name_of_whoever_builds_it(folder, monkeypatch):
    monkeypatch.setattr(release, "_private", lambda: ["Ann Example", "Example"])
    rewrite(folder, "README.md", lambda t: t + "by Ann Example")
    found(folder, "personal name")


def test_an_approved_author_line_may_stand(store, tmp_path, monkeypatch):
    monkeypatch.setattr(release, "_private", lambda: ["Ann Example"])
    out = release.build([release.from_store(store[0], "natural", COMMIT)], tmp_path / "out", author="Ann Example (2026)")["open"]
    assert release.check(out, fresh=False) == [] and "Ann Example (2026)" in (out / "README.md").read_text()


def test_credits_and_tiers(folder):
    credit = load_registry()["os_terrain50"]["licence"]["attribution"]
    rewrite(folder, "README.md", lambda t: t.replace(credit, ""))
    found(folder, "README.md: no credit for os_terrain50")
    m = json.loads((folder / "release.json").read_text())
    (folder / "release.json").write_text(json.dumps(m | {"tier": "non-commercial"}))
    found(folder, "tier 'non-commercial' holds open files")


@pytest.mark.parametrize("name,text,what", [
    ("a.csv", "place,h\nMade-up Wood,2\n", "test or sealed places"), ("a.csv", "station,flow\n39001,2\n", "test or sealed places"),
    ("a.csv", "nrfa_station,flow\n1,2\n", "must stay here .nrfa"), ("a.csv", "profile,ph\nwosis 7,5\n", "must stay here .wosis"), ("a.pkl", "x", "not a kind of file")])
def test_data_that_must_stay(folder, name, text, what):
    add(folder, name, text)
    found(folder, what, {"made-up wood", "39001"})


def test_a_number_that_only_looks_like_a_station_may_stand(folder):
    add(folder, "a.csv", "cell,flow\n39001,2\n")
    assert release.check(folder, {"39001"}, fresh=False) == []


def test_closed_places_come_from_the_lists(tmp_path):
    (tmp_path / "x_split.csv").write_text("name,part\nOne,build\nTwo,test\nThree,sealed\n")
    assert release.closed_places(tmp_path) == {"two", "three"}


def test_size(folder, monkeypatch):
    monkeypatch.setattr(release, "MOST_BYTES", 10)
    monkeypatch.setattr(release, "MOST_IN_FOLDER", 1)
    found(folder, "over the hub's 0")
    found(folder, "in one folder")


def test_tiers_lie_apart(tmp_path):
    parts = [table(tmp_path), table(tmp_path, ["os_terrain50", "chelsa_trace21k"], name="past")]
    out = release.build(parts, tmp_path / "out")
    assert set(out) == {"open", "share-alike"} and (out["share-alike"] / "past/a.csv").exists() and not (out["open"] / "past").exists()
    assert "license: cc-by-sa-4.0" in (out["share-alike"] / "README.md").read_text()
    assert [release.check(f, fresh=False) for f in out.values()] == [[], []]


def test_a_non_commercial_source_makes_a_tier_of_its_own(tmp_path, monkeypatch):
    lic = {"class": licence.NC, "name": "CC BY-NC 4.0", "url": "u", "attribution": "Someone 2020", "verified": "today"}
    out = release.build([table(tmp_path, ["theirs", "os_terrain50"], {"theirs": {"title": "Theirs", "version": "1", "licence": lic}})], tmp_path / "out")
    assert list(out) == ["non-commercial"] and "license: other" in (out["non-commercial"] / "README.md").read_text()


@pytest.mark.parametrize("source,what", [("trace21k_ii", "no licence"), ("emodnet_geology", "local use only"), ("hutton_soils250k", "email"), ("bgs_sdtm", "Permission"), ("nobody", "in no list")])
def test_what_is_not_clear_stops_the_build(tmp_path, source, what):
    with pytest.raises(release.ReleaseError, match=f"{source}: .*{what}"):
        release.build([table(tmp_path, [source])], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_licence_nobody_read_stops_it_and_no_known_one_can_be_restated(tmp_path):
    lic = {"class": licence.OPEN, "name": "CC0 1.0", "url": "u", "attribution": "x"}
    with pytest.raises(release.ReleaseError, match="never read"):
        release.build([table(tmp_path, ["new"], {"new": {"title": "n", "version": "1", "licence": lic}})], tmp_path / "out")
    with pytest.raises(release.ReleaseError, match="other licences"):
        release.build([table(tmp_path, ["trace21k_ii"], {"trace21k_ii": {"title": "n", "version": "1", "licence": lic | {"verified": "x"}}}, name="b")], tmp_path / "out")


@pytest.fixture
def lines(tmp_path):
    """A river of three pixels and a stream, on the grid of all Britain."""
    from wold.rivers import BRITAIN, Network

    cell, f = np.array([5000, 5001, 18_201, 31_401]), np.ones(4, "f4")
    n = Network(cell, np.array([2, 2, 3, -1], "i4"), f, 4 * f, f, f * 0.01, np.arange(4, dtype="i4"), np.outer([1, 1, 2, 2], np.ones(12)).astype("f4"), BRITAIN)
    n.save(tmp_path / "britain-x.npz")
    return n, tmp_path / "britain-x.npz"


def test_river_lines_go_beside_a_store_with_their_own_credits(store, lines, tmp_path):
    out = release.build([release.from_store(store[0], "natural", COMMIT), release.from_rivers(lines[1], "rivers", "1" * 40, "recorded")], tmp_path / "out")
    assert set(out) == {"open"} and release.check(out["open"], fresh=False) == []
    m, card = release.read(out["open"]), (out["open"] / "README.md").read_text()
    file = next(f for f in m["files"] if f["path"] == "rivers/britain-x.npz")
    assert set(file["sources"]) == set(release.RIVER_SOURCES["recorded"]) and not any("chelsa" in s for s in file["sources"])
    assert m["made"]["rivers"]["commit"] == "1" * 40 and "not those that wold's report was scored on" in card and "National Grid" in card and "`slope`: the length" in card
    from wold.rivers import Network

    assert Network.load(out["open"] / file["path"]).name() == lines[0].name()


def test_the_river_cards_own_lines_run(lines, tmp_path, capsys, monkeypatch):
    out = release.build([release.from_rivers(lines[1], "rivers", COMMIT, "once")], tmp_path / "out")["open"]
    code = re.search(r"```python\n(.*?)```", (out / "README.md").read_text(), re.S).group(1)
    monkeypatch.chdir(out)
    exec(code, {})
    assert capsys.readouterr().out.strip() == "largest river: 2 m3/s at 250075 E 1229925 N"
    assert "license: cc-by-4.0" in (out / "README.md").read_text() and "hadukgrid_monthly" not in release.read(out)["sources"]


def test_river_lines_that_may_not_go(lines, tmp_path):
    n, path = lines
    with pytest.raises(release.ReleaseError, match="by which rule"):
        release.from_rivers(path, "rivers", COMMIT)
    for bad, what in ((replace(n, bounds=(0, 0, 1000, 1000)), "all Great Britain"), (replace(n, down=np.array([2, 0, 3, -1])), "come before"), (replace(n, z=n.z[:2]), "one length"), (replace(n, flow=n.flow * np.nan), "without a value")):
        bad.save(tmp_path / "bad.npz")
        with pytest.raises(release.ReleaseError, match=what):
            release.from_rivers(tmp_path / "bad.npz", "rivers", COMMIT, "recorded")


def test_a_store_that_says_it_stays_here(store, tmp_path):
    shutil.copytree(store[0], tmp_path / "s")
    p = tmp_path / "s/open/manifest.json"
    m = json.loads(p.read_text())
    p.write_text(json.dumps(m | {"licence": {"name": "none: for use on this machine", "redistribute": False, "because": ["drowned"], "restrictions": ["a guess"]}}))
    with pytest.raises(release.ReleaseError, match="for use on this machine"):
        release.from_store(tmp_path / "s", "x", COMMIT)


def test_text_in_arrays_is_read(tmp_path, folder):
    np.savez(folder / "a.npz", site=np.array(["Secret Moss"]))
    found(folder, "test or sealed", {"secret moss"})


# The door


class Hall:
    """A local folder in place of the hub."""

    def __init__(self, at):
        self.at = at

    def __call__(self, folder, to, version, update):
        shutil.copytree(folder, self.at / to)


def person(monkeypatch):
    for k in ("CI", "CLAUDECODE", "CODEX_SANDBOX", "PYTEST_CURRENT_TEST"):
        monkeypatch.delenv(k, raising=False)
    for s in ("stdin", "stdout"):
        monkeypatch.setattr(sys, s, type("Tty", (), {"isatty": lambda self: True, "write": lambda self, x: None, "flush": lambda self: None})())
    monkeypatch.setattr(release, "_opens", lambda *a: [])


@pytest.mark.parametrize("why", ["CI", "CLAUDECODE", "no keyboard"])
def test_no_script_or_agent_gets_through(folder, tmp_path, monkeypatch, why):
    person(monkeypatch)
    if why == "no keyboard":
        monkeypatch.setattr(sys, "stdin", type("Pipe", (), {"isatty": lambda self: False})())
    else:
        monkeypatch.setenv(why, "1")
    with pytest.raises(release.ReleaseError, match="only a person"):
        release.publish(folder, "a", "v1", ask=lambda _: release.word_for(folder), send=Hall(tmp_path))
    assert not (tmp_path / "a").exists()


@pytest.mark.parametrize("said", ["", "y", "yes", "publish", "publish 000000000000"])
def test_only_the_word_for_this_folder_opens_it(folder, tmp_path, monkeypatch, said):
    person(monkeypatch)
    with pytest.raises(release.ReleaseError, match="not published"):
        release.publish(folder, "a", "v1", ask=lambda _: said, send=Hall(tmp_path))
    assert not (tmp_path / "a").exists()


def test_a_faulty_folder_is_refused_even_with_the_word(folder, tmp_path, monkeypatch):
    person(monkeypatch)
    (folder / "stray.csv").write_text("a\n")
    with pytest.raises(release.ReleaseError, match="not ready"):
        release.publish(folder, "a", "v1", ask=lambda _: release.word_for(folder), send=Hall(tmp_path))
    assert not (tmp_path / "a").exists()


def test_with_the_word_it_arrives_whole(folder, tmp_path, monkeypatch):
    person(monkeypatch)
    release.publish(folder, "a", "v1", ask=lambda _: release.word_for(folder), send=Hall(tmp_path))
    assert release.read(tmp_path / "a")


def test_the_page_of_blockers_is_todays():
    from pathlib import Path

    page = Path(__file__).parents[1] / "docs/release-blockers.md"
    if not page.exists():
        pytest.skip("the page is not in the public copy")
    assert page.read_text() == release.blockers()


class Api:
    """Stands in for the hub's own client."""

    there, tags, did = False, (), []

    def repo_exists(self, repo_id, repo_type):
        return self.there

    def list_repo_refs(self, repo_id, repo_type):
        return type("Refs", (), {"tags": [type("Tag", (), {"name": t})() for t in self.tags]})()

    def __getattr__(self, name):
        def call(**how):
            self.did.append((name, how))
            return type("Commit", (), {"oid": "c" * 40})()

        return call


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", type("M", (), {"HfApi": Api}))
    monkeypatch.setattr(Api, "did", [])
    return Api


def test_a_first_release_is_private_and_a_later_one_a_new_tag(api, monkeypatch, tmp_path):
    release._hub(tmp_path, "a/b", "v1", False)
    assert [n for n, _ in api.did] == ["create_repo", "upload_folder", "create_tag"] and api.did[0][1]["private"] is True
    assert api.did[2][1]["tag"] == "v1" and api.did[2][1]["revision"] == "c" * 40
    api.did.clear()
    monkeypatch.setattr(api, "there", True)
    monkeypatch.setattr(api, "tags", ("v1",))
    release._hub(tmp_path, "a/b", "v2", True)
    assert [n for n, _ in api.did] == ["upload_folder", "create_tag"] and api.did[0][1]["delete_patterns"] == "*"


@pytest.mark.parametrize("there,version,update,what", [(True, "v2", False, "there already"), (True, "v1", True, "never changes"), (False, "v2", True, "not there")])
def test_nothing_is_written_over_unasked(api, monkeypatch, tmp_path, there, version, update, what):
    monkeypatch.setattr(api, "there", there)
    monkeypatch.setattr(api, "tags", ("v1",))
    with pytest.raises(release.ReleaseError, match=what):
        release._hub(tmp_path, "a/b", version, update)
    assert api.did == []


def test_a_version_has_a_plain_name(folder, monkeypatch):
    person(monkeypatch)
    with pytest.raises(release.ReleaseError, match="a version is"):
        release.publish(folder, "a", "main", ask=lambda _: release.word_for(folder), send=Hall(folder))


@pytest.mark.parametrize(("settings", "count"), [
    ({"width_rule": "hey", "heights": "water", "beds": "even"}, 5),
    ({"width_rule": "rhs", "heights": "water", "beds": "even"}, 4),
    ({"width_rule": "rhs", "heights": "water", "beds": "pixel"}, 3),
    ({"width_rule": "rhs", "heights": "ground", "beds": "even"}, 2),
    ({}, 3),  # Before the heights option, heights started at the ground.
])
def test_release_counts_stream_height_assumptions_like_the_card(store, tmp_path, settings, count):
    from wold import card

    manifest = {k: v for k, v in store[1].items() if k not in ("heights", "width_rule", "beds")} | settings
    folder = tmp_path / "open"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    field = "`height_over_stream[class]`"
    part = release.from_store(tmp_path, "natural", COMMIT)
    assert f"{field} rests on {count} assumed numbers." in part["guessed"]
    assert f"- {field} ({count})" in card.render(manifest)
