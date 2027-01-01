import json

import pytest
from conftest import BOX

from wold import licence
from wold.cut import cut
from wold.licence import LicenceError
from wold.sources import ChecksumError, Raw, load_registry

LIC = {s: v["licence"] for s, v in load_registry().items()}


def pick(*ids):
    return {s: LIC[s] for s in ids}


def test_registry_is_complete():
    for s, v in load_registry().items():
        assert v["licence"]["class"] in licence.CLASSES, s
        assert all(v["licence"][k] for k in ("name", "url", "attribution", "verified")), s


@pytest.mark.parametrize("profile,source,ok", [
    ("open", "os_terrain50", True), ("open", "chelsa_trace21k", True), ("open", "bgs_sdtm", False),
    ("noncommercial", "bgs_sdtm", True), ("noncommercial", "chelsa_trace21k", False),
    ("everything", "bgs_sdtm", True), ("everything", "chelsa_trace21k", True),
])
def test_profiles(profile, source, ok):
    if ok:
        licence.check(pick(source), profile)
    else:
        with pytest.raises(LicenceError):
            licence.check(pick(source), profile)


@pytest.mark.parametrize("profile", sorted(licence.PROFILES))
def test_share_alike_never_meets_noncommercial(profile):
    with pytest.raises(LicenceError):
        licence.check(pick("bgs_sdtm", "chelsa_trace21k"), profile)


def test_two_share_alike_licences_conflict():
    with pytest.raises(LicenceError, match="different share-alike"):
        licence.check(pick("soilgrids2017_depth", "chelsa_trace21k"), "everything")


def test_output_licence_takes_the_strictest_terms():
    assert licence.output_licence(pick("chelsa_v21"))["name"] == "CC0 1.0"
    assert licence.output_licence(pick("chelsa_v21", "os_vmd"))["name"].startswith("CC BY 4.0")
    assert licence.output_licence(pick("os_vmd", "chelsa_trace21k"))["name"] == "CC BY-SA 4.0"
    assert licence.output_licence(pick("os_vmd", "bgs_sdtm"))["redistribute"] == "non-commercial only"


@pytest.mark.parametrize("profile", ["noncommercial", "everything"])
def test_bgs_terms_travel_with_the_thickness_model(raw, tmp_path, profile):
    cut(BOX, profile, tmp_path / "with", raw, use={"depth": ["bgs_sdtm"]}, habitat_preset="mosaic")
    d = tmp_path / "with" / profile
    m, text, about = json.loads((d / "manifest.json").read_text()), (d / "LICENCE.md").read_text(), (d / "CARD.md").read_text()
    assert "not CC BY-NC" in m["licence"]["name"] and "BGS Non-Commercial Use Licence" in m["licence"]["name"]
    assert len(m["licence"]["restrictions"]) == len(LIC["bgs_sdtm"]["terms"]) >= 5
    for t in LIC["bgs_sdtm"]["terms"]:
        assert t in text and t in about and any(t in r for r in m["licence"]["restrictions"])
    assert any("AI or ML techniques" in t for t in m["licence"]["restrictions"])
    assert LIC["bgs_sdtm"]["url"] in text and LIC["bgs_sdtm"]["attribution"] in text
    cut(BOX, profile, tmp_path / "without", raw)
    m = json.loads((tmp_path / "without" / profile / "manifest.json").read_text())
    assert not m["licence"]["restrictions"] and "AI or ML" not in (tmp_path / "without" / profile / "LICENCE.md").read_text()


def test_licence_report_covers_every_file_read(store):
    root, m, _ = store
    text = (root / "open/LICENCE.md").read_text()
    for s, v in m["sources"].items():
        if s == "rhs":
            assert v["fitted_params"] == ["bank_top_coef", "bank_top_exponent"]
        else:
            assert v["files"], f"{s} is listed but nothing of it was read"
        assert f"`{s}`" in text


def test_card_counts_priors_and_lists_every_field(store):
    from wold import card
    from wold.habitat import PARAMS

    root, m, _ = store
    text = (root / "open/CARD.md").read_text()
    assert all(f"`{k}`" in text for k in m["fields"]) and all(v["title"] in text for v in m["sources"].values())
    named = {k for names, _ in card.PRIORS.values() for k in names}
    fallback = {"transmissivity_unknown", "runoff_unknown_mm"}  # used only where a source is missing
    assert {k for k, (_, s) in PARAMS.items() if s.startswith("prior")} - fallback <= named
    assert all(card.priors(k, "present")[0] for k, v in m["fields"].items() if v.get("confidence") == "prior")


def test_cut_refuses_before_writing(raw, tmp_path):
    with pytest.raises(LicenceError):
        cut(BOX, "open", tmp_path / "o", raw, use={"depth": ["bgs_sdtm"]})
    with pytest.raises(LicenceError):
        cut(BOX, "everything", tmp_path / "o", raw, use={"depth": ["bgs_sdtm"], "climate": ["chelsa_trace21k"]})
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("profile,use,expect", [
    ("noncommercial", {"depth": ["bgs_sdtm"]}, "non-commercial"),
    ("open", {"climate": ["chelsa_trace21k"]}, "CC BY-SA 4.0"),
    ("open", {"depth": ["soilgrids2017_depth"]}, "ODbL"),
])
def test_report_names_sources_and_licence(raw, tmp_path, profile, use, expect):
    cut(BOX, profile, tmp_path / "o", raw, use=use)
    text = (tmp_path / "o" / profile / "LICENCE.md").read_text()
    m = json.loads((tmp_path / "o" / profile / "manifest.json").read_text())
    assert expect in m["licence"]["name"] and m["licence"]["name"] in text
    assert "rhs" not in m["sources"]
    for s in m["sources"]:
        assert f"`{s}`" in text and LIC[s]["attribution"] in text
    assert use[next(iter(use))][0] in m["sources"]


def test_changed_raw_file_is_refused(raw_dir, tmp_path):
    raw = Raw([tmp_path / "raw", raw_dir], download=False)  # the real registry, made-up files
    with pytest.raises(ChecksumError):
        raw.get("os_terrain50", "os_terrain50/terr50_gagg_gb.zip")
