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
    assert not licence.output_licence(pick("os_vmd", "bgs_sdtm"))["redistribute"]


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
    for s in m["sources"]:
        assert f"`{s}`" in text and LIC[s]["attribution"] in text
    assert use[next(iter(use))][0] in m["sources"]


def test_changed_raw_file_is_refused(raw_dir, tmp_path):
    raw = Raw([tmp_path / "raw", raw_dir], download=False)  # the real registry, made-up files
    with pytest.raises(ChecksumError):
        raw.get("os_terrain50", "os_terrain50/terr50_gagg_gb.zip")
