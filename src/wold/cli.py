from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .cut import (
    ADAPTERS,
    COASTS,
    FLOOD_RULES,
    MARGIN_M,
    REGIONS,
    STREAMS_MARGIN_M,
    WATER_MODES,
    cut,
    recut,
    with_sun,
)
from .grid import Grid, utm_grid
from .habitat import BEDS, FOLLOW, HEIGHTS, PRESETS, WIDTH_RULES
from .licence import PROFILES, LicenceError
from .sources import Raw, load_registry


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["release"]:
        from .release import main as release

        sys.exit(release(argv[1:]))
    if argv[:1] == ["peat"]:
        from .history.nation import main as peat

        return peat(argv[1:])
    if argv[:1] == ["raw"]:
        from .sources.fetching import main as raw_maps

        sys.exit(raw_maps(argv[1:]))
    ap = argparse.ArgumentParser(prog="wold")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cut", help="write a tile store for a box")
    c.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("XMIN", "YMIN", "XMAX", "YMAX"))
    c.add_argument("--crs", default="EPSG:27700", help="CRS of --bbox, or 'lonlat' to cut in the local UTM zone")
    c.add_argument("--res", type=float, required=True, help="cell size, m")
    c.add_argument("--profile", choices=sorted(PROFILES), default="open")
    c.add_argument("--out", required=True)
    c.add_argument("--region", choices=sorted(REGIONS))
    c.add_argument("--use", action="append", default=[], metavar="VARIABLE=SOURCE[,SOURCE]",
                   help=f"override the sources of one of {', '.join(ADAPTERS)}")
    c.add_argument("--habitats", choices=PRESETS)
    c.add_argument("--water", choices=WATER_MODES, default="present", help="natural leaves out canals, drains and reservoirs; wild gives back the natural lakes among those reservoirs, in Britain")
    c.add_argument("--floodplain", choices=FLOOD_RULES, default="path",
                   help="path: along flow paths (GFPLAIN); level: all joined ground below the nearest river's flood level")
    c.add_argument("--heights", choices=HEIGHTS, default="water",
                   help="heights over the stream count from its water, or from the ground of its pixel as before 2026-12-22")
    c.add_argument("--bank-scour", type=float, help="yearly chance that the river clears a riverbank stand; 0.03 before 2026-12-22")
    c.add_argument("--bank-flood-days", type=float, help="days a year that the bank top is under water; 40 before 2026-12-22")
    c.add_argument("--floodplain-flood-days", type=float, help="days a year that the floodplain is under water, gauges say 2.2, the default; 10 before 2026-12-23")
    c.add_argument("--terrain", help="fine terrain for habitats, if not the elevation source")
    c.add_argument("--context", nargs=4, type=float, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                   help="wider British box whose rivers flow into this one")
    c.add_argument("--block", type=int, default=256, help="cells along a block edge")
    c.add_argument("--split", metavar="DIR", help="route river basins in turn, with pixel layers in this scratch directory")
    c.add_argument("--bands", metavar="NORTHING[,NORTHING]", help="with --split, cut the box in bands parted here, each by itself; rivers may not reach 100 km past a band")
    c.add_argument("--follow", choices=FOLLOW, default="arrows", help="which way mapped rivers run in Great Britain: as the map says, or as the terrain lets them, as before 2026-12-23")
    c.add_argument("--width-rule", choices=WIDTH_RULES, default="hey", help="bankfull channel width from five times mean flow (hey) or the River Habitat Survey fit (rhs)")
    c.add_argument("--beds", choices=BEDS, default="even", help="the level of a river pixel: evened along the river, or its own ground, as before 2026-12-23")
    c.add_argument("--more", metavar="WHAT[,WHAT]", default="", help="more fields. units: rock and drift by how they carry water. depth_class: how deep the soil parent material map says the ground can be dug. valleys: with parts, place inferred channels at slope minima near convergent channels (building). convergent: with parts, require a local peak in drained area for inferred channels (building). parts: each cell's free ground in fifths by its drainage. streams: which cell's stream each cell drains to, and its flow; boxes only.")
    c.add_argument("--no-sun", action="store_true", help="leave out evaporation by the sun, which a British cut has beside that by warmth; runs on the store must then ask for warmth by name")
    c.add_argument("--margin", type=float, default=MARGIN_M, metavar="M", help=f"fine ground read about the box, m; streams need {STREAMS_MARGIN_M} or more")
    c.add_argument("--coast", choices=COASTS, default="next", help="warmth and rain on land that HadUK-Grid leaves out: from the next source, or carried from HadUK-Grid's nearest squares")
    c.add_argument("--no-download", action="store_true")
    c.add_argument("--overwrite", action="store_true")
    r = sub.add_parser("recut", help="cut a store again by the settings in its manifest, and say what differs")
    r.add_argument("store")
    r.add_argument("--out", required=True)
    r.add_argument("--profile", choices=sorted(PROFILES), default="open")
    r.add_argument("--split", metavar="DIR", help="scratch directory, if the store was cut basin by basin")
    r.add_argument("--no-download", action="store_true")
    b = sub.add_parser("sun", help="a store again with evaporation by the sun beside its own by warmth, all else as it is")
    b.add_argument("store")
    b.add_argument("--out", required=True)
    b.add_argument("--profile", choices=sorted(PROFILES), default="open")
    b.add_argument("--no-download", action="store_true")
    sub.add_parser("peat", help="grow the peat of all Britain through 11,700 years: wold peat says how", add_help=False)
    sub.add_parser("release", help="lay out, check and describe a dataset release: wold release -h", add_help=False)
    sub.add_parser("raw", help="which raw maps are here, and the fetching of the open ones: wold raw -h", add_help=False)
    sub.add_parser("sources", help="list the source registry")
    p = sub.add_parser("provenance", help="write tables of every rule and number, with status and source")
    p.add_argument("out")
    k = sub.add_parser("cards", help="run the checks and print the scorecards")
    k.add_argument("only", nargs="*", help="cards or checks, such as 5 or 5.5; all if left out")
    k.add_argument("--slow", action="store_true", help="also run checks of over a minute")
    k.add_argument("--no-save", action="store_true", help="do not add to checks/results")
    k.add_argument("--release", action="store_true", help="also open the sealed parts: for a release only")
    k.add_argument("--build", action="store_true", help="leave test halves shut, and count no look at them")
    k.add_argument("--checks", type=Path, default=Path("checks"))
    a = ap.parse_args(argv)

    if a.cmd == "cards":
        from .cards import cards

        sys.exit(cards(a.checks.resolve(), a.only, a.slow, not a.no_save, a.release, a.build))

    if a.cmd == "provenance":
        from .provenance import write

        write(Path(a.out))
        return

    if a.cmd == "sources":
        for s, v in load_registry().items():
            print(f"{s:22} {v['licence']['class']:14} {v['licence']['name'][:40]:42} {v['title']}")
        return
    if a.cmd == "sun":
        try:
            m = with_sun(a.store, a.out, Raw.default(download=not a.no_download), a.profile)
        except (LicenceError, ValueError, FileExistsError) as e:
            sys.exit(f"wold: {e}")
        print(f"{a.out}/{a.profile}: pet_sun on {m['fields']['pet_sun']['land_coverage']:.2%} of land")
        return
    if a.cmd == "recut":
        try:
            _, odd = recut(a.store, a.out, Raw.default(download=not a.no_download), a.profile, a.split)
        except (LicenceError, ValueError, FileExistsError) as e:
            sys.exit(f"wold: {e}")
        print("the same, block for block" if not odd else f"{len(odd)} differ: {', '.join(odd[:10])}")
        return
    try:
        grid = utm_grid(*a.bbox, a.res) if a.crs == "lonlat" else Grid(a.crs, a.res, *a.bbox)
        use = {k: [s for s in v.split(",") if s] for k, v in (u.split("=", 1) for u in a.use)}
        m = cut(
            grid, a.profile, a.out, Raw.default(download=not a.no_download), region=a.region, use=use, habitat_preset=a.habitats, terrain=a.terrain, context=Grid(grid.crs, 50, *a.context) if a.context else None,
            block=a.block, overwrite=a.overwrite, water=a.water, floodplain=a.floodplain, heights=a.heights, follow=a.follow, beds=a.beds, width_rule=a.width_rule, sun=False if a.no_sun else None, scratch=a.split, bands=tuple(float(v) for v in a.bands.split(",")) if a.bands else (), more=tuple(v for v in a.more.split(",") if v), margin=a.margin, coast=a.coast,
            bank={k: v for k, v in {"scour": a.bank_scour, "flood_days": a.bank_flood_days, "floodplain_flood_days": a.floodplain_flood_days}.items() if v is not None},
        )  # fmt: skip
    except (LicenceError, ValueError, FileExistsError) as e:
        sys.exit(f"wold: {e}")
    size = sum(b["bytes"] for b in m["blocks"])
    missing = [k for k, v in m["fields"].items() if v["status"] == "missing"]
    print(f"{a.out}/{a.profile}: {m['shape'][0]} x {m['shape'][1]} cells, {len(m['blocks'])} files, {size / 1e6:.2f} MB, {m['seconds']} s")
    print(f"licence: {m['licence']['name']}")
    print(f"missing: {', '.join(missing) or 'none'}")
