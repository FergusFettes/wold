"""`wold raw`: which raw maps are here, and the fetching of those with an open, direct address. The registry says of each source how it is had: `had: command` (here), `cut` (a cut takes the
part it needs by itself), or why a person must fetch it."""

from __future__ import annotations

import argparse
import json
import sys
import time

import requests

from . import AGENT, ChecksumError, MissingRaw, Raw, load_registry

FOR = {  # what each use of wold needs
    "elsewhere": ("copernicus_glo30", "chelsa_v21"),
    "britain": ("os_terrain50", "os_vmd", "bgs625k", "bgs_spmm", "os_open_rivers", "os_open_names", "chelsa_v21"),
}
PAGE, TRIES = 250, 12  # features asked for at once, fewer after a page that breaks off; failures in a row before it is given up


def pages(url: str) -> dict:
    """All features of an OGC API collection."""
    out, limit, failed = [], PAGE, 0
    while True:
        try:
            r = requests.get(url, params={"f": "json", "limit": limit, "offset": len(out)}, headers=AGENT, timeout=300)
            r.raise_for_status()
            got = r.json()
        except (requests.RequestException, ValueError):
            failed += 1
            if failed == TRIES:
                raise
            limit = max(limit // 2, 1)
            time.sleep(2)
            continue
        failed, limit = 0, min(limit * 2, PAGE)
        out += got["features"]
        if not got["features"] or len(out) >= got["numberMatched"]:
            return {"type": "FeatureCollection", "features": out}


def files(source: str) -> list[dict]:
    """The raw files of a source that the command fetches: path and url."""
    from . import ground

    extra = {"os_open_rivers": (ground.RIVERS, ground.RIVERS_URL), "os_open_names": (ground.NAMES, ground.NAMES_URL)}
    return [dict(zip(("path", "url"), extra[source], strict=True))] if source in extra else load_registry()[source].get("files", [])


def fetch(raw: Raw, source: str, newer: bool = False) -> None:
    """Bring the files of one source. `newer`: take what the address gives today, if its makers have changed it since wold recorded it."""
    how = load_registry()[source]["had"]
    if how == "cut":
        raise ValueError(f"{source}: a cut fetches the part it needs by itself")
    if how != "command":
        raise ValueError(f"{source} has to be fetched by hand: {how}")
    for f in files(source):
        if raw.exists(f["path"]):
            raw.get(source, f["path"])
        elif f["url"].endswith("/items"):
            raw.add(source, f["path"], f["url"], lambda tmp, url=f["url"]: tmp.write_text(json.dumps(pages(url))), newer)
        elif raw.fetch_url(source, f["path"], f["url"], newer) is None:
            raise MissingRaw(f"{source}: nothing at {f['url']}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="wold raw", description="Without arguments: each raw map, whether it is here, and how it is had.")
    ap.add_argument("fetch", nargs="*", metavar="SOURCE", help=f"sources to bring, or a set of them: {', '.join(FOR)}")
    ap.add_argument("--newer", action="store_true", help="take what an address gives today, though it is not what wold recorded")
    a = ap.parse_args(argv)
    raw, known = Raw.default(), load_registry()
    want = list(dict.fromkeys(s for w in a.fetch for s in FOR.get(w, (w,))))
    if odd := [s for s in want if s not in known]:
        print(f"wold: no source {', '.join(odd)}: `wold raw` lists them", file=sys.stderr)
        return 1
    bad = 0
    for s in want:
        if known[s]["had"] == "cut" and s not in a.fetch:
            continue
        try:
            fetch(raw, s, a.newer)
            print(f"{s}: here")
        except ChecksumError as e:
            print(f"{s}: {e}. If its makers have a new edition, --newer takes it", file=sys.stderr)
            bad = 1
        except (ValueError, MissingRaw, requests.RequestException) as e:
            print(f"wold: {e}", file=sys.stderr)
            bad = 1
    if not want:
        for s, v in known.items():
            fs = files(s)
            here = "here" if fs and all(raw.exists(f["path"]) for f in fs) else ""
            how = {"command": f"wold raw {s}", "cut": "comes with a cut"}.get(v["had"], f"by hand: {v['had']}")
            print(f"{s:26} {here:5} {v.get('mb', ''):>5} MB  {how}" if "mb" in v else f"{s:26} {here:5} {'':8}  {how}")
    return bad
