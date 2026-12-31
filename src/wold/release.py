"""A folder ready for a dataset hub, made from stores or from any folder that describes itself in a release.yaml; the checks before it may go; and
the one door it would go by, which only a person at a keyboard can open.

    python: build, check, read, blockers, publish      shell: wold release ...

A release is one folder for each licence tier. Tiers are worked out from the sources of what is in it, never given. The same input gives the same bytes."""

from __future__ import annotations

import csv
import getpass
import io
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from importlib import resources
from importlib.metadata import version
from pathlib import Path

import numpy as np
import rasterio
import yaml

from . import card, licence
from .sources import load_registry, sha256
from .store import FORMAT as STORE_FORMAT

FORMAT = "wold-release/1"
TIERS = {"open": {licence.OPEN, licence.ATTRIB}, "share-alike": {licence.SHARE_ALIKE}, "non-commercial": {licence.NC}}
HUB_LICENCE = {"CC BY 4.0": "cc-by-4.0", "CC BY-SA 4.0": "cc-by-sa-4.0", "CC0 1.0": "cc0-1.0"}  # all else is "other", with its name
# The hub's own words, read 2026-12-24 at https://huggingface.co/docs/hub/storage-limits: "File size: <200GB", "Files per repo: <100k", "Entries per folder: <10k"
MOST_BYTES, MOST_FILES, MOST_IN_FOLDER = 200 * 10**9, 100_000, 10_000
KINDS = {".tif", ".json", ".md", ".png", ".csv", ".npz"}
TEXT = {".json", ".md", ".csv", ""}
CLOSED_WORDS = ("nrfa", "wosis", "spade", "do-not-open")  # river archive, licensed soil profiles, sealed folders
SECRETS = r"hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|eyJ[\w-]{10,}\.eyJ[\w-]{10,}|(?i:api[_-]?key|token|password|secret)\s*[:=]\s*[\"']?[\w-]{12,}"
HOMES = r"/Users/\w|/home/\w|[A-Z]:\\\\?Users\\"
EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
NOT_FACTS = ("soil_depth", "base_status", "wetness", "wetness_rescaled")
MAP_FAULTS = (
    "A square of 1 km has one warmth from foot to top.",
    "The floodplain is too narrow along great rivers: beside the Thames it holds 62 % of the mapped river silt.",
)  # from the list of known limits, checks/LIMITS.md


BY_WARMTH = "`pet` comes from warmth alone: 17 to 20 % too high over 200 m, too low in spring everywhere."
BY_SUN = "`pet_sun` is 7 % under the weather stations' own below 100 m and 1 % under over 300 m, in the middle of 50 stations. Stream widths, and so banks and floodplains, still follow `pet`."


class ReleaseError(ValueError):
    """This may not be released as it stands; the message says what is wrong."""


def _notes() -> dict:
    return yaml.safe_load((resources.files("wold.sources") / "release.yaml").read_text())


# What goes in


def from_store(root: Path, name: str, commit: str) -> dict:
    """A store of tiles, <root>/<profile>/, as a part of a release. `commit`: of the wold that cut it. A store stays whole, so all its files carry all its sources."""
    folder = next(iter(sorted(Path(root).glob("*/manifest.json"))), None)
    if folder is None:
        raise ReleaseError(f"{root} holds no store")
    m = json.loads(folder.read_text())
    if m["format"] != STORE_FORMAT:
        raise ReleaseError(f"{root}: store format {m['format']!r}, this wold reads {STORE_FORMAT!r}")
    if m["licence"]["redistribute"] is False:
        raise ReleaseError(f"{root} says of itself: {m['licence']['name']}. " + " ".join(m["licence"]["restrictions"]))
    sources, stem = sorted(m["sources"]), f"{name}/{m['profile']}"
    fields = {k: {"units": v["units"], "missing": "NaN", "note": v["note"].replace("landsim's lookup", "looked up"), "guessed": v.get("confidence") == "prior"} | ({"values": v["enum"]} if "enum" in v else {})
              for k, v in m["fields"].items() if v["status"] != "missing"}  # fmt: skip
    by = {g: list(dict.fromkeys(b["field"] for b in bands)) for g, bands in m["groups"].items()}
    files = [{"path": f"{stem}/{b['path']}", "from": folder.parent / b["path"], "sha256": b["sha256"], "crs": m["crs"], "res": m["res"], "bounds": b["bounds"], "fields": by[b["group"]], "sources": sources} for b in m["blocks"]]
    files.append({"path": f"{stem}/manifest.json", "from": folder, "crs": m["crs"], "res": m["res"], "bounds": m["bounds"], "fields": [], "sources": sources})
    ny, nx = m["shape"]
    water = {"natural": "Drains, canals and reservoirs are left out, as far as they can be told.", "wild": "Drains, canals and reservoirs are left out, as far as they can be told; natural lakes that a dam changed are given back at the size surveyed about 1904, good to about a quarter.", "present": "Water is as mapped today, drains and reservoirs too."}[m["water"]]
    guessed = [f"`{k}` rests on {n} assumed number{'s' * (n > 1)}." for k in fields if (n := card.priors(k, m["water"])[0])]
    first = next((f for f in files if "elevation" in f["fields"] and f["bounds"][2] - f["bounds"][0] >= 100 * m["res"]), files[0])
    return {
        "first": [f"**This is worked out by a computer program, wold, from the maps credited below. It is not a survey: nobody visited these {m['res']:g} m squares.** Fields marked *Guessed* follow from "
                  "assumed rules. Use them to compare one kind of ground with another, or to start a model from; not as the true value at a place."],
        "name": name, "title": f"The ground of {m['region'].title()} on a {m['res']:g} m grid", "files": files, "fields": fields, "extra": {},
        "made": {"package": "wold", "version": m["wold"], "commit": commit},
        "holds": [f"`{stem}/`: {ny} x {nx} cells of {m['res']:g} m, {m['crs']}, {len(m['blocks'])} GeoTIFFs. {water}",
                  "Habitat classes, in the order of the bands `site_fraction[class].0` on: " + ", ".join(c["name"] for c in m["classes"]) + "." if m["classes"] else "No habitat classes."],
        "how": ["Heights, mapped water, geology and climate are averaged from finer open maps to each square.",
                "Habitats follow from height over the nearest river and from slope, on 50 m pixels, and are given as shares of the square. The rules and every number behind them are listed with their sources in the wold package.",
                *([f"`pet_sun` was laid beside the other fields by wold at commit {m['code']['sun']['commit']}; nothing else in the store was changed. wold 0.1.0 runs on `pet`; later versions run on this one, unless told `evaporation=\"warmth\"`."] if "sun" in (m.get("code") or {}) else [])],
        "guessed": guessed, "faults": card.faults(m) + ([BY_WARMTH, *([BY_SUN] if "pet_sun" in fields else []), *MAP_FAULTS] if m["region"] == "britain" and m["res"] == 1000 else []),
        "not_for": ["Planning, building, flood risk or farming decisions on a real site.", "Judging one field or one wood: a square is an average, and its habitats have shares but no places.",
                    f"Use as measurements: {', '.join(f'`{k}`' for k in NOT_FACTS)} are guesses by rule."],
        "try": f'import rasterio\nground = rasterio.open("{first["path"]}"); print(ground.descriptions[0], ground.read(1).shape)\n', "map": files,
    }  # fmt: skip


RIVER_SOURCES = {"recorded": ("os_terrain50", "os_open_rivers", "hadukgrid", "hadukgrid_monthly", "bgs625k", "rhs"), "once": ("os_terrain50", "os_open_rivers", "hadukgrid", "bgs625k", "rhs")}
KNOWN_RIVERS = {"42889e6ad168": "recorded"}  # by the start of the file's sha256: britain-recorded-3f8ee24f, the river lines of the report


def from_rivers(path: Path, name: str, commit: str, waits: str | None = None) -> dict:
    """The national river lines (rivers.Network.save) as a part of a release. `commit`: of the wold that made them. `waits`: the rule their months were made by (rivers.cut), which decides what
    they are made from; the file does not say it, so it must be given for any but the report's own."""
    from .rivers import BRITAIN, RES, Network

    path = Path(path)
    mark = sha256(path)
    waits = waits or KNOWN_RIVERS.get(mark[:12])
    if waits not in RIVER_SOURCES:
        raise ReleaseError(f"{path.name}: say by which rule its months were made, {' or '.join(RIVER_SOURCES)}; the file does not tell, and its credits hang on it")
    n = Network.load(path)
    size = len(n.cell)
    if tuple(n.bounds) != BRITAIN or not n.complete:
        raise ReleaseError(f"{path.name}: not the rivers of all Great Britain")
    if not size or any(len(v) != size for v in (n.down, n.area_km2, n.z, n.floor, n.slope, n.reach, n.flow)) or n.flow.shape != (size, 12):
        raise ReleaseError(f"{path.name}: its lists are not of one length")
    if ((n.down != -1) & ((n.down <= np.arange(size)) | (n.down >= size))).any():
        raise ReleaseError(f"{path.name}: a pixel does not come before the one it flows to")
    if not all(np.isfinite(v).all() for v in (n.area_km2, n.z, n.floor, n.slope, n.flow)):
        raise ReleaseError(f"{path.name}: a pixel without a value")
    file, years = f"{name}/{path.name}", "through the thirty recorded years 1981 to 2010" if waits == "recorded" else "through one average year of 1981 to 2010"
    says = lambda units, note: {"units": units, "missing": "none", "note": note}  # noqa: E731
    fields = {
        "cell": says("1", f"which {RES:g} m pixel: row x {n.shape[1]} + column, rows from the north, of a grid of {n.shape[0]} x {n.shape[1]} from 0 E, {BRITAIN[3]} N"),
        "down": says("1", "the place in these lists of the next pixel downstream; -1 where the river ends. A pixel always comes before the one it flows to"),
        "area_km2": says("km2", "land that drains to the pixel"),
        "flow": says("m3/s", "mean flow of each month, January first. Worked out, not gauged"),
        "z": says("m", "level of the water, made to fall all the way down"),
        "floor": says("m", "the terrain at the pixel, mostly the river's bank"),
        "slope": says("1", "fall over length, over 1 to 10 km of river"),
        "reach": says("1", "a number for each stretch between two joins"),
        "about": says("text", "the box, whether the map is whole, and the numbers of wold's rules for width and depth, as JSON"),
    }
    return {
        "first": ["**These rivers are worked out by a computer program, wold, from the maps credited below. No flow here is a measurement.**"],
        "name": name, "title": "The rivers of Great Britain as linked lines, with their flow by month", "fields": fields, "extra": {}, "map": [],
        "files": [{"path": file, "from": path, "sha256": mark, "crs": "EPSG:27700", "res": RES, "bounds": list(BRITAIN), "fields": list(fields), "sources": list(RIVER_SOURCES[waits])}],
        "made": {"package": "wold", "version": version("wold-ground"), "commit": commit},
        "holds": [f"`{file}`: {size:,} river pixels of {RES:g} m on the British National Grid (EPSG:27700), from 1 km2 of drained land (more on bare chalk), as numpy arrays. Water runs as it would without weirs, locks or canals.",
                  "Width, depth and speed are not in the file: `wold.rivers.Network.load(file)` works them out from the flow. `wold.MapGround(store, box, rivers=file)` runs a store of tiles with these rivers."],
        "how": ["Ways of water follow the 50 m terrain, steered by the mapped rivers and the way their arrows point.",
                f"A year's flow is rain less evaporation, summed down the river. Its months come from soil run {years}, and from water that waits in the rock; how long it waits was fitted to river gauges.",
                "The numbers for width and depth in `about` were fitted to sites of the River Habitat Survey."],
        "guessed": ["`slope`: the length of river it is taken over, and its least value on flat and tidal reaches, are assumed.",
                    "Runoff is assumed where there is no climate: slivers of coast that the Met Office's grid leaves out.",
                    "All rivers begin to run at a set area of drained land, whatever the ground but bare chalk."],
        "faults": [
            "Against gauges yearly flow is within a factor of 2 at 96 % of 197 rivers, and winter flow over summer flow is 1.19 times out in the middle." if mark[:12] in KNOWN_RIVERS else "These lines are not those that wold's report was scored on.",
            "In the dry east summer flow reads low by today's gauges, most of all below towns, whose waste water is not in it.",
            "Width comes within a factor of 1.5 at 64 % of surveyed sites and summer depth at 46 %: both fail wold's own marks.",
            "Rivers follow the map that steers them, so their place is no test of the rules. Lines run on through lakes. Small headwater streams are the terrain's own.",
            "All streams share the country's dry years: none runs dry before another."],
        "not_for": ["Flood risk, navigation, fishing, abstraction or any decision on a real river.", "Use as measured flow. For that, go to the gauges."],
        "try": f'import numpy as np\nwith np.load("{file}") as f:\n    cell, down, flow = f["cell"], f["down"], f["flow"].mean(1)\ni = flow.argmax(); print("largest river:", round(float(flow[i])), "m3/s at", cell[i] % {n.shape[1]} * {RES:g} + {RES / 2:g}, "E", {BRITAIN[3]} - cell[i] // {n.shape[1]} * {RES:g} - {RES / 2:g}, "N")\n',
    }  # fmt: skip


def from_folder(root: Path) -> dict:
    """Any folder with a release.yaml: `name`, `title`, `made` (package, version, commit), `fields` (name: units, missing, note), `files` (path, fields, sources, and crs, res and
    bounds if it is a map), `first` (lines for the top of the card, if any), `holds`, `how`, `guessed`, `faults`, `not_for`, `try`; and `sources`, for those that wold's own list lacks, in the form of that list."""
    d = yaml.safe_load((Path(root) / "release.yaml").read_text())
    if lacks := {"name", "title", "made", "fields", "files", "holds", "how", "guessed", "faults", "not_for", "try"} - set(d):
        raise ReleaseError(f"release.yaml says nothing of {sorted(lacks)}")
    if lacks := {"package", "version", "commit"} - set(d["made"]):
        raise ReleaseError(f"release.yaml: `made` lacks {sorted(lacks)}")
    files = []
    for f in d["files"]:
        path = Path(root) / f["path"]
        if not path.resolve().is_relative_to(Path(root).resolve()):
            raise ReleaseError(f"{f['path']} lies outside {root}")
        if unknown := set(f["fields"]) - set(d["fields"]):
            raise ReleaseError(f"{f['path']}: no units for {sorted(unknown)}")
        files.append({"crs": None, "res": None, "bounds": None} | f | {"from": path, "path": f"{d['name']}/{f['path']}"})
    return d | {"files": files, "extra": d.get("sources", {}), "map": []}


def stops(ids: Iterable[str], known: dict[str, dict]) -> list[str]:
    """Why these sources may not be released, one line each."""
    out, notes = [], _notes()["sources"]
    for s in sorted(set(ids)):
        lic = known.get(s, {}).get("licence", {})
        note = notes.get(s, {})
        if s not in known:
            out.append(f"{s}: in no list of sources")
        elif not all(lic.get(k) for k in ("name", "url", "attribution", "class")) or lic["name"].startswith("none"):
            out.append(f"{s}: no licence")
        elif not lic.get("verified"):
            out.append(f"{s}: its licence was never read")
        elif lic["class"] == licence.RESTRICTED:
            out.append(f"{s}: for local use only. {note.get('clears', '')}".rstrip())
        elif note.get("stops"):
            out.append(f"{s}: {note['clears']}")
    return out


def tier(ids: Iterable[str], known: dict[str, dict]) -> str:
    """The strictest tier among these sources."""
    has = {known[s]["licence"]["class"] for s in ids}
    return "non-commercial" if licence.NC in has else "share-alike" if licence.SHARE_ALIKE in has else "open"


# The folder


def build(parts: list[dict], out: Path, author: str | None = None) -> dict[str, Path]:
    """Write `out`/<tier>/ for each tier the parts' sources make, and return them. Stops at any source that may not go, naming all of them."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} is there already; give a new name")
    if len({p["name"] for p in parts}) < len(parts):
        raise ReleaseError("two parts have one name")
    known = load_registry()
    for p in parts:
        if clash := sorted(k for k, v in p["extra"].items() if k in known and known[k]["licence"] != v["licence"]):
            raise ReleaseError(f"{p['name']} gives other licences than are known for {clash}")
        known = p["extra"] | known
    files = [f | {"part": p["name"]} for p in parts for f in p["files"]]
    if bare := [f["path"] for f in files if not f["sources"]]:
        raise ReleaseError(f"no sources given for {bare[:3]}")
    if bad := stops((s for f in files for s in f["sources"]), known):
        raise ReleaseError("not to be released:\n" + "\n".join(bad))
    by: dict[str, list[dict]] = {}
    for f in files:
        by.setdefault(tier(f["sources"], known), []).append(f)
    for some in by.values():
        licence.check({s: known[s]["licence"] for f in some for s in f["sources"]}, "everything")
    tmp = out.with_name(f".{out.name}.part")
    if tmp.exists():
        raise FileExistsError(f"{tmp} is left from a build that failed; remove it")
    for t, some in by.items():
        _folder(tmp / t, t, some, [p for p in parts if any(f["part"] == p["name"] for f in some)], known, author)
    tmp.rename(out)
    return {t: out / t for t in by}


def _folder(root: Path, t: str, files: list[dict], parts: list[dict], known: dict, author: str | None) -> None:
    listed = []
    for f in sorted(files, key=lambda f: f["path"]):
        to = root / f["path"]
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f["from"], to)
        mark = sha256(to)
        if f.get("sha256", mark) != mark:
            raise ReleaseError(f"{f['from'].name} does not match the checksum its store gives")
        listed.append({k: f[k] for k in ("path", "crs", "res", "bounds", "fields")} | {"sha256": mark, "bytes": to.stat().st_size, "sources": sorted(f["sources"])})
    ids = sorted({s for f in files for s in f["sources"]})
    terms = licence.output_licence({s: known[s]["licence"] for s in ids})
    used = {s: {k: known[s][k] for k in ("title", "version", "licence")} for s in ids}
    m = {"format": FORMAT, "tier": t, "licence": terms, "author": author, "made": {p["name"]: p["made"] for p in parts}, "sources": used,
         "fields": {p["name"]: {k: v for k, v in p["fields"].items() if any(k in f["fields"] for f in files if f["part"] == p["name"])} for p in parts}}  # fmt: skip
    picture = _map(root, [f for f in files if any(f["path"] == g["path"] for p in parts for g in p["map"])])
    (root / "LICENSE").write_text(_terms(terms, used))
    (root / "README.md").write_text(_card(m, parts, picture))
    for name in ("LICENSE", "README.md", *([picture] if picture else [])):
        listed.append({"path": name, "crs": None, "res": None, "bounds": None, "fields": [], "sha256": sha256(root / name), "bytes": (root / name).stat().st_size, "sources": ids})
    (root / "release.json").write_text(json.dumps(m | {"files": sorted(listed, key=lambda f: f["path"])}, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def _terms(terms: dict, used: dict) -> str:
    lines = [f"This dataset: {terms['name']}.", "", *[f"- {t}" for t in terms["restrictions"]], *([""] if terms["restrictions"] else []), "It is made from:", ""]
    for s in used.values():
        lines += [f"{s['title']}, {s['version']}", f"  {s['licence']['name']}, {s['licence']['url']}", f"  {s['licence']['attribution']}", ""]
    return "\n".join(lines)


def _map(root: Path, files: list[dict]) -> str | None:
    """A picture of the land's height, with mapped water, at most 700 pixels wide."""
    tiles = [f for f in files if {"elevation", "land_fraction"} <= set(f["fields"])]
    if not tiles:
        return None
    first = tiles[0]["path"].split("/")[0]
    tiles, res = [f for f in tiles if f["path"].split("/")[0] == first], tiles[0]["res"]
    x0, y0, x1, y1 = (g(f["bounds"][i] for f in tiles) for i, g in enumerate((min, min, max, max)))
    z, wet = np.full((round((y1 - y0) / res), round((x1 - x0) / res)), np.nan), np.zeros((round((y1 - y0) / res), round((x1 - x0) / res)))
    for f in tiles:
        with rasterio.open(root / f["path"]) as src:
            at = dict(zip(src.descriptions, src.indexes, strict=True))
            r, c = round((y1 - f["bounds"][3]) / res), round((f["bounds"][0] - x0) / res)
            window = np.s_[r : r + src.height, c : c + src.width]
            land = src.read(at["land_fraction"])
            z[window] = np.where(land >= 0.5, src.read(at["elevation"]), np.nan)
            if "open_water_fraction" in at:
                wet[window] = np.nan_to_num(src.read(at["open_water_fraction"]))
    skip = max(1, -(-z.shape[1] // 700))
    z, wet = z[::skip, ::skip], wet[::skip, ::skip]
    land, h = np.isfinite(z), np.nan_to_num(z)
    dy, dx = np.gradient(h, res * skip)
    shade = np.clip(0.92 + 4 * (dx - dy), 0.65, 1.1)
    steps = np.array([0, 60, 200, 400, 700, 1300])
    colours = np.array([[196, 214, 168], [222, 222, 170], [208, 186, 138], [176, 146, 112], [160, 140, 130], [245, 245, 245]])
    rgb = np.stack([np.interp(h, steps, colours[:, i]) * shade for i in range(3)])
    rgb = np.where(land & (wet < 0.5), rgb, np.array([176, 205, 224])[:, None, None])
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="PNG", width=z.shape[1], height=z.shape[0], count=3, dtype="uint8") as dst:
            dst.write(np.clip(rgb, 0, 255).astype("uint8"))
        (root / "map.png").write_bytes(mem.read())
    return "map.png"


def _names(fields: dict[str, dict]) -> list[str]:
    """What the numbers of each class field stand for."""
    said: dict[str, list[str]] = {}
    for part in fields.values():
        for k, v in part.items():
            if "values" in v:
                said.setdefault(", ".join(f"{i} {str(n).replace('_', ' ')}" for i, n in enumerate(v["values"])), []).append(f"`{k}`")
    return [*(["## Class numbers", ""] if said else []), *[f"- {', '.join(dict.fromkeys(ks))}: {names}." for names, ks in said.items()], *([""] if said else [])]


def _card(m: dict, parts: list[dict], picture: str | None) -> str:
    terms, title = m["licence"], parts[0]["title"] if len(parts) == 1 or len({p["title"] for p in parts}) == 1 else "; ".join(p["title"] for p in parts)
    hub = HUB_LICENCE.get(terms["name"].split(",")[0], "other")
    has_tif = any(f["path"].endswith(".tif") for p in parts for f in p["files"])
    is_gb = any(f.get("crs") == "EPSG:27700" for p in parts for f in p["files"]) or "britain" in title.lower()
    tags = ["geospatial", "earth-observation", "climate", "hydrology", "ecology", "forestry", *(["geotiff", "cog"] if has_tif else []), *(["great-britain", "united-kingdom"] if is_gb else [])]
    head = {"pretty_name": title, "license": hub} | ({"license_name": re.sub(r"[^a-z0-9]+", "-", terms["name"].lower()).strip("-")[:60]} if hub == "other" else {}) | {"tags": tags}
    every = lambda k: list(dict.fromkeys(v for p in parts for v in p.get(k, [])))  # noqa: E731
    made = "; ".join(f"{k}: {v['package']} {v['version']}, commit {v['commit']}" for k, v in m["made"].items())
    cite = (f"{m['author']}. " if m["author"] else "") + f"{title}. {made}."
    lines = ["---", yaml.safe_dump(head, sort_keys=False, allow_unicode=True).rstrip(), "---", "", f"# {title}", ""]
    lines += [*every("first"), *([""] if every("first") else [])]
    if picture:
        lines += [f"![Height of the land, with its lakes]({picture})", ""]
    lines += ["## What it holds", "", *[f"- {v}" for v in every("holds")], "", "| Field | Unit | What it is |", "|---|---|---|"]
    for name, fields in m["fields"].items():
        lines += [f"| `{k}`{'' if len(parts) == 1 else f' ({name})'} | {v['units']} | {str(v['note']).replace('|', '/')}{' **Guessed.**' if v.get('guessed') else ''} |" for k, v in fields.items()]
    lines += ["", "Gaps are NaN unless `release.json` says otherwise. It also gives each file's box, cell size, sources and checksum, and the names behind the numbers of each `enum`.", "", *_names(m["fields"]), "## Open it", "", "```python", *[p["try"].rstrip() for p in parts], "```", ""]
    if has_tif:
        lines += [
            "**In QGIS (no Python; Windows, macOS and Linux):** every `.tif` block is a Cloud-Optimised GeoTIFF. Open `Layer → Add Layer → Add Raster Layer → Protocol: HTTP(S)` and paste the raw file URL of any block from this dataset.",
            "",
            "**Stream a box in Python with `wold`:** install it (`pip install wold-ground`) and call `wold.britain((xmin, ymin, xmax, ymax))` or `wold.datasets.tiles(url, bounds=...)` to read only the blocks your box touches.",
            "",
        ]
    lines += ["## How it was made", "", *[f"- {v}" for v in every("how")], "", "## What is guessed", "", *[f"- {v}" for v in every("guessed") or ["Nothing."]], "", "## Known faults", "", *[f"- {v}" for v in every("faults") or ["None known."]], ""]
    lines += ["## What it is not for", "", *[f"- {v}" for v in every("not_for")], "", "## Licence", "", f"{terms['name']}. The terms of each source are in `LICENSE`.", "", *[f"- {t}" for t in terms["restrictions"]], *([""] if terms["restrictions"] else [])]
    lines += ["## Credits", "", *[f"- {s['title']}: {s['licence']['attribution']}" for s in m["sources"].values()], "", "## How to cite", "", cite, ""]
    return "\n".join(lines)


# The checks


def _private() -> list[str]:
    """This machine's user and the name and address its commits carry."""
    said = [subprocess.run(["git", "config", k], capture_output=True, text=True).stdout.strip() for k in ("user.name", "user.email")]
    return [w for w in (getpass.getuser(), *said, *said[0].split()) if len(w) > 3]


def closed_places(folder: Path) -> set[str]:
    """Names and numbers of test and sealed places, from the lists of how places were dealt (checks/data/*_split.csv)."""
    out = set()
    for p in sorted(Path(folder).glob("*_split.csv")):
        for r in csv.DictReader(io.StringIO(p.read_text())):
            if r.get("part", r.get("split")) in ("test", "sealed", "kept"):
                out |= {r[k].strip().lower() for k in ("square", "square_100km", "src_id", "file", "name", "site_id") if r.get(k)}
    return out


def _cells(path: Path) -> tuple[list[str], list[tuple[str, str]]]:
    """Column names of a table, and its (column, text) cells; arrays of text in a .npz count as columns."""
    if path.suffix == ".csv":
        rows = list(csv.reader(io.StringIO(path.read_text())))
        return rows[0] if rows else [], [(c, v) for r in rows[1:] for c, v in zip(rows[0], r, strict=False)]
    with np.load(path, allow_pickle=False) as z:
        return list(z.files), [(k, str(v)) for k in z.files if z[k].dtype.kind in "US" for v in z[k].ravel()]


def read(folder: Path) -> dict:
    """The manifest of a release that was fetched, once every file is there and matches its checksum."""
    folder = Path(folder)
    m = json.loads((folder / "release.json").read_text())
    if m["format"] != FORMAT:
        raise ReleaseError(f"release format {m['format']!r}, this wold reads {FORMAT!r}")
    off = [f["path"] for f in m["files"] if not (folder / f["path"]).is_file() or sha256(folder / f["path"]) != f["sha256"]]
    if off:
        raise ReleaseError(f"{len(off)} files are missing or not as they were published: {', '.join(off[:5])}")
    return m


def check(folder: Path, closed: set[str] = frozenset(), fresh: bool = True) -> list[str]:
    """What is wrong with a release folder, one line each; empty if it may go. `closed`: places that must not be in any table. `fresh`: open it by the card's own lines, in an environment with
    nothing but rasterio."""
    folder, bad = Path(folder), []
    here = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() or p.is_symlink())
    try:
        m = read(folder)
    except (OSError, ValueError, KeyError) as e:
        bad.append(f"manifest: {e}")
        try:
            m = json.loads((folder / "release.json").read_text())
            m["files"], m["sources"], m["tier"], m["licence"]["name"]
        except (OSError, ValueError, KeyError, TypeError):
            return bad
    known, listed = load_registry(), {f["path"] for f in m["files"]}
    if more := sorted(set(here) - listed - {"release.json"}):
        bad.append(f"files the manifest does not name: {', '.join(more[:5])}")
    bad += [f"{f['path']}: no box, cell size or sources" for f in m["files"] if f["path"].endswith(".tif") and not (f["bounds"] and f["res"] and f["sources"] and f["fields"])]
    # licences
    ids = {s for f in m["files"] for s in f["sources"]}
    if ids != set(m["sources"]):
        bad.append(f"sources of the files and of the whole differ: {', '.join(sorted(ids ^ set(m['sources'])))}")
    known = {k: v for k, v in m["sources"].items() if k not in known} | known
    if stopped := stops(ids | set(m["sources"]), known):
        bad += [f"licence: {s}" for s in stopped]
    else:
        strict = {f["path"]: tier(f["sources"], known) for f in m["files"]}
        if wrong := [p for p, t in strict.items() if t != m["tier"]]:
            bad.append(f"licence: tier {m['tier']!r} holds {strict[wrong[0]]} files: {', '.join(wrong[:3])}")
        try:
            licence.check({s: known[s]["licence"] for s in ids}, "everything")
            if licence.output_licence({s: known[s]["licence"] for s in ids}) != m["licence"]:
                bad.append("licence: not what its sources give")
        except licence.LicenceError as e:
            bad.append(f"licence: {e}")
    text = {p: (folder / p).read_text(errors="replace") for p in here if Path(p).suffix in TEXT}
    credits = [known[s]["licence"]["attribution"] for s in ids if s in known]
    for page in ("README.md", "LICENSE"):
        flat = " ".join(text.get(page, "").split())
        bad += [f"{page}: no credit for {s}" for s in sorted(ids) if s in known and " ".join(known[s]["licence"]["attribution"].split()) not in flat]
    # what must not be in it
    allowed = [m["author"] or "", *credits]
    names = [re.compile(rf"\b{re.escape(w)}\b", re.I) for w in _private()]
    for p in here:
        kind, raw = Path(p).suffix, (folder / p).read_bytes()
        if kind not in KINDS and p != "LICENSE":
            bad.append(f"{p}: not a kind of file for a release")
        words = text.get(p, "")
        if kind == ".tif":
            with rasterio.open(folder / p) as src:
                words = json.dumps([src.tags(), *[src.tags(i) for i in src.indexes], src.descriptions])
        for a in allowed:
            words = words.replace(a, "") if a else words
        if re.search(HOMES.encode(), raw):
            bad.append(f"{p}: a home folder")
        if re.search(SECRETS, words):
            bad.append(f"{p}: looks like a key or a token")
        if (mail := re.search(EMAIL, words)) or any(n.search(words) for n in names):
            bad.append(f"{p}: a personal name or address" + (f" ({mail.group()})" if mail else ""))
        if kind in (".csv", ".npz"):
            columns, cells = _cells(folder / p)
            if hit := [w for w in CLOSED_WORDS if any(w in v.lower() for v in (p, *columns, *(c for _, c in cells)))]:
                bad.append(f"{p}: data that must stay here ({', '.join(hit)})")
            by_name = {c for c in columns if re.search(r"station|gauge|site|square|place|name|(^|_)id$", c, re.I)}
            if hit := sorted({v for c, v in cells if v.strip().lower() in closed and (c in by_name or re.search(r"[a-z]", v, re.I))}):
                bad.append(f"{p}: {len(hit)} test or sealed places, {hit[0]} among them")
        elif any(w in p.lower() for w in CLOSED_WORDS):
            bad.append(f"{p}: data that must stay here")
    # size
    inside: dict[str, int] = {}
    for p in here:
        size, up = (folder / p).stat().st_size, str(Path(p).parent)
        inside[up] = inside.get(up, 0) + 1
        if size > MOST_BYTES:
            bad.append(f"{p}: {size / 1e9:.0f} GB, over the hub's {MOST_BYTES / 1e9:.0f}")
    if len(here) > MOST_FILES or max(inside.values(), default=0) > MOST_IN_FOLDER:
        bad.append(f"{len(here)} files, {max(inside.values())} in one folder: over the hub's {MOST_FILES} and {MOST_IN_FOLDER}")
    if fresh:
        bad += _opens(folder, text.get("README.md", ""))
    return bad


def _opens(folder: Path, page: str) -> list[str]:
    code = re.search(r"```python\n(.*?)```", page, re.S)
    if not code:
        return ["README.md: no lines that show how to open it"]
    clean = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "UV_CACHE_DIR")}
    r = subprocess.run(["uv", "run", "--isolated", "--no-project", "--with", "rasterio", "python", "-c", code.group(1)], cwd=folder, env=clean, capture_output=True, text=True)
    return [f"README.md: its own lines fail: {r.stderr.strip().splitlines()[-1]}"] if r.returncode else []


# What still stands in the way


def blockers() -> str:
    """A page of each source that is not clear, quickest to clear first: from the registry and sources/release.yaml."""
    notes, known, rows = _notes(), load_registry(), []
    for s, v in known.items():
        if v["licence"]["class"] == licence.RESTRICTED and s not in notes["sources"]:
            rows.append((9, v["title"], {"words": v["licence"]["verified"], "where": v["licence"]["url"], "clears": "Not yet looked into.", "stops": True}))
    rows += [(n["order"], known[s]["title"] + f" (`{s}`)", n) for s, n in notes["sources"].items()] + [(n["order"], n["what"], n) for n in notes["other"]]
    out = ["# What stands between wold and a release", "", "Written by `wold release blockers`, from `sources/registry.yaml` and `sources/release.yaml`. Quickest to clear first.", ""]
    for _, title, n in sorted(rows, key=lambda r: (r[0], r[1])):
        out += [f"## {title}", ""]
        if "stops" in n:
            out += ["Stops any build that holds it." if n["stops"] else "Does not stop a build.", ""]
        out += [f"- {what}: {n[k]}" for k, what in (("words", "What was found"), ("where", "Where"), ("holds", "What holds it"), ("clears", "What would clear it")) if k in n] + [""]
    clear = sorted(v["title"] for s, v in known.items() if v["licence"]["class"] != licence.RESTRICTED and not notes["sources"].get(s, {}).get("stops"))
    return "\n".join(out + ["## Clear", "", *[f"- {t}" for t in clear], ""])


# The door


def word_for(folder: Path) -> str:
    """What a person must type to publish this very folder."""
    return f"publish {sha256(Path(folder) / 'release.json')[:12]}"


def _hub(folder: Path, to: str, version: str, update: bool) -> None:
    from huggingface_hub import (
        HfApi,  # not among wold's needs: whoever publishes installs it and signs in
    )

    hub, what = HfApi(), {"repo_id": to, "repo_type": "dataset"}
    if there := hub.repo_exists(**what):
        if not update:
            raise ReleaseError(f"{to} is there already; --update puts a new version in it")
        if version in {t.name for t in hub.list_repo_refs(**what).tags}:
            raise ReleaseError(f"{to} has a version {version} already, and a version never changes; give the next name")
    elif update:
        raise ReleaseError(f"{to} is not there to be updated")
    if not there:
        hub.create_repo(**what, private=True)
    done = hub.upload_folder(**what, folder_path=str(folder), delete_patterns="*", commit_message=version)  # one commit: files that the release no longer has go in it too
    hub.create_tag(**what, tag=version, revision=done.oid)


def publish(folder: Path, to: str, version: str, update: bool = False, ask: Callable[[str], str] = input, send: Callable[[Path, str, str, bool], None] = _hub, closed: set[str] = frozenset()) -> None:
    """Send a release to a new private repository of the hub, tagged `version`. Only for a person at a keyboard, who types the word for this folder; never for a script, a test run or an agent.
    Making it public is a second act, by hand, on the hub's own page. `update`: put it in a repository that is there, in place of what it holds; if that one is public, so is this, at once. Older versions
    stay under their tags, and no tag is ever moved."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()) or any(os.environ.get(k) for k in ("CI", "CLAUDECODE", "CODEX_SANDBOX", "PYTEST_CURRENT_TEST")):
        raise ReleaseError("only a person at a keyboard may publish")
    if not re.fullmatch(r"v\d+(\.\d+)*", version):
        raise ReleaseError(f"a version is v1, v2 or v2.1, not {version!r}")
    if bad := check(folder, closed):
        raise ReleaseError("not ready:\n" + "\n".join(bad))
    if ask(f"This sends {folder} to {to} as {version}{', in place of what is there, and at once to everyone if that is public' if update else ', a new private repository'}. Type '{word_for(folder)}' to go on: ") != word_for(folder):
        raise ReleaseError("not published")
    send(Path(folder), to, version, update)


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="wold release")
    sub = ap.add_subparsers(dest="do", required=True)
    b = sub.add_parser("build", help="lay out stores, river lines (a .npz) or folders with a release.yaml, as a dataset hub expects; one folder for each licence tier")
    b.add_argument("what", nargs="+", metavar="[NAME=]FOLDER or FILE.npz")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--commit", help="of the wold that cut the stores")
    b.add_argument("--rivers-commit", help="of the wold that made the river lines")
    b.add_argument("--waits", choices=list(RIVER_SOURCES), help="the rule the river lines' months were made by, if they are not the report's own")
    b.add_argument("--author", default="Fergus Fettes", help="the author line of the citation")
    c = sub.add_parser("check", help="say what is wrong with a release folder; ends with 1 if anything is")
    c.add_argument("folder", type=Path)
    c.add_argument("--dealt", type=Path, default=Path("checks/data"), help="where the lists of test and sealed places lie")
    r = sub.add_parser("read", help="check the files of a release that was fetched against its manifest")
    r.add_argument("folder", type=Path)
    k = sub.add_parser("blockers", help="write the page of what stands in the way")
    k.add_argument("out", type=Path)
    p = sub.add_parser("publish", help="send a release to the hub: only for a person at a keyboard")
    p.add_argument("folder", type=Path)
    p.add_argument("to", metavar="OWNER/NAME")
    p.add_argument("version", help="its tag: v1, v2")
    p.add_argument("--update", action="store_true", help="a new version of what is there already")
    p.add_argument("--dealt", type=Path, default=Path("checks/data"))
    a = ap.parse_args(argv)
    if a.do == "blockers":
        a.out.write_text(blockers())
        return 0
    try:
        if a.do == "build":
            parts = []
            for w in a.what:
                name, _, folder = w.rpartition("=")
                if folder.endswith(".npz"):
                    if not a.rivers_commit:
                        raise ReleaseError("--rivers-commit is needed: river lines do not say which wold made them")
                    parts.append(from_rivers(Path(folder), name or "rivers", a.rivers_commit, a.waits))
                elif (Path(folder) / "release.yaml").exists():
                    parts.append(from_folder(Path(folder)))
                elif a.commit:
                    parts.append(from_store(Path(folder), name or Path(folder).name, a.commit))
                else:
                    raise ReleaseError("--commit is needed: a store does not say which wold cut it")
            for t, folder in build(parts, a.out, a.author).items():
                files = [f for f in folder.rglob("*") if f.is_file()]
                print(f"{t}: {folder}, {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB")
        elif a.do == "read":
            m = read(a.folder)
            print(f"{len(m['files'])} files as published; {m['licence']['name']}")
        else:
            closed = closed_places(a.dealt)
            if not closed:
                raise ReleaseError(f"no lists of test and sealed places in {a.dealt}")
            if a.do == "publish":
                publish(a.folder, a.to, a.version, a.update, closed=closed)
            elif bad := check(a.folder, closed):
                print("\n".join(bad))
                return 1
            else:
                print("nothing wrong found")
    except (ReleaseError, licence.LicenceError, OSError) as e:
        sys.exit(f"wold release: {e}")
    return 0
