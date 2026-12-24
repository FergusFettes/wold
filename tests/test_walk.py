"""The walk on a made-up package, as another package would use it."""

import sys

import pytest
import yaml

from wold.provenance.walk import STATUSES, Book

RECORDS = {
    "rules": {"growth": {"code": ["a.grow"], "equation": "x * 7", "status": "fitted", "cite": "none", "read": "none", "how": "h", "numbers": {7: "by eye"}}}, "plumbing": ["b.far"],
    "constants": {"default_read": {"a.speed": "source"}}, "implied": {}, "tables": {"b.LIMIT": {"what": "w", "status": "prior", "cite": "none"}}}  # fmt: skip


@pytest.fixture
def book(tmp_path, monkeypatch):
    root = tmp_path / "madeup_pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "a.py").write_text("NOTE = 'x'\n\ndef grow(x):\n    return x * 7\n")
    (root / "b.py").write_text("import a_package_nobody_has\n\nLIMIT = 9 * 9\n\ndef far():\n    return LIMIT\n")
    monkeypatch.syspath_prepend(tmp_path)
    for name in ("madeup_pkg", "madeup_pkg.a"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    def made(records=RECORDS, **more):
        (tmp_path / "records.yaml").write_text(yaml.safe_dump(records))
        how = {"not_rules": {"a": {"NOTE"}}, "given": {"a.speed": {"walk": (1.4, "fitted: by eye"), "run": (4.0, "Smith 1990")}}, "text_only": frozenset({"b"}), "statuses": (*STATUSES, "fitted")}
        return Book("madeup_pkg", ("a", "b"), tmp_path / "records.yaml", **(how | more))

    return made


def test_a_full_book_lacks_nothing(book):
    b = book()
    assert not {k: v for k, v in b.missing().items() if v}
    assert {c["name"]: (c["status"], c["read"]) for c in b.constants()} == {"walk": ("fitted", "source"), "run": ("published", "source")}
    assert b.module_tables() == {"b.LIMIT": "9 * 9"}


def test_what_is_missing_is_named(book):
    b = book(RECORDS | {"rules": {}, "tables": {}, "plumbing": ["b.far", "b.gone"]})
    got = b.missing()
    assert got["functions with no record"] == ["a.grow"] and got["records of no function"] == ["b.gone"] and got["tables with no record"] == ["b.LIMIT"]
    assert "a.grow: 7" in book(RECORDS | {"rules": {"growth": RECORDS["rules"]["growth"] | {"numbers": {}}}}).missing()["numbers with no record"]


def test_a_status_the_book_does_not_know(book):
    assert "growth" in book(statuses=STATUSES).missing()["bad status"]


def test_a_package_has_its_own_word_for_a_guess(book):
    guessed = {"given": {"a.speed": {"walk": (1.4, "assumed: by eye"), "run": (4.0, "Smith 1990")}}, "guess": "assumed", "statuses": ("published", "assumed")}
    assert {c["name"]: c["status"] for c in book(**guessed).constants()} == {"walk": "assumed", "run": "published"}
    without = {k: v for k, v in RECORDS["constants"].items() if k != "default_read"}
    assert book(RECORDS | {"constants": without}, **guessed).missing()["bad status"].count("run") == 1


def test_what_the_walk_lets_pass_can_be_looked_over(book, tmp_path):
    b = book(RECORDS | {"plumbing": ["a.grow"], "rules": {}})
    (tmp_path / "madeup_pkg" / "a.py").write_text("class Set:\n    speed: float = 7.5\n    half: float = 0.5\n\ndef grow(x):\n    return x * 7\n")
    assert b.unseen() == {"numbers in plumbing": {"a.grow": [7]}, "class defaults": {"a.Set.speed": "7.5"}}
