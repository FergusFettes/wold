"""The dataset card of a store: everything in it follows from the manifest."""

from __future__ import annotations

import json
from pathlib import Path

from .habitat import PARAMS

_CHANNEL = ("channel_min_km2", "river_carve_m")
_WIDTH = ("bankfull_x_mean",)
_NATURAL = 8  # sources/ground.py: STRAIGHT, LINK_SHARE, NAME_REACH_M, DITCH_REACH_M, LINK_REACH_M, POOL_WIDTH_M, CHANNEL_ASPECT, TARN_RELIEF_M
# Assumed numbers behind each field: names in PARAMS, and counts held elsewhere with what they are.
PRIORS = {
    "soil_depth": (("soil_max_m",), {}),
    "base_status": ((), {"lookup values, 16 bedrock and 12 superficial classes": 28, "weight of cover against bedrock": 1}),
    "dammed_lake": ((), {"share of today's reservoir over which a lake keeps today's outline": 1, "place of the old shore in a raised reservoir": 1}),
    "site_fraction[class]": ((*_CHANNEL, *_WIDTH, "river_burn_km2", "bank_widths", "bank_min_m", "bank_max_m", "river_max_width_m",
                              "floodplain_min_km2", "steep_deg", "band_edges_m"), {}),
    "soil_depth[class]": (("soil_max_m",), {}),
    "base_status[class]": ((), {"lookup values, 16 bedrock and 12 superficial classes": 28, "weight of cover against bedrock": 1}),
    "height_over_stream[class]": ((*_CHANNEL, *_WIDTH, "bed_reach_m", "bank_top_min_width_m"), {}),
    "hill_lift[class]": ((*_CHANNEL, "floodplain_min_km2", "steep_deg", "band_edges_m"), {}),
    "wetness[class]": (("wet_slope_floor", "river_carve_m"), {"transmissivity by geology": 4, "fixed values for water and riverbank": 2}),
    "wetness_rescaled[class]": (("wet_slope_floor", "river_carve_m"),
                                {"transmissivity by geology": 4, "class wetness values, which set its level": 8}),
    **dict.fromkeys(("part_to_hollow", "part_drain", "part_slope"), (("hollow_slope_floor", "hollow_far_m", "valley_search_m", "bank_widths", "bank_min_m", "bank_max_m", "floodplain_min_km2"), {})),
}
CLASS_KEYS = ("wetness", "flood_days", "scour", "treeless")


def priors(field: str, water: str, *, valleys: bool = False, width_rule: str = "hey", heights: str = "water", beds: str = "even") -> tuple[int, list[str]]:
    """How many assumed numbers a field rests on, and which."""
    names, other = PRIORS.get(field, ((), {}))
    out, n = [], 0
    for k in names:
        if k in _WIDTH and width_rule == "rhs":
            continue
        if k == "bed_reach_m" and (heights == "ground" or beds == "pixel"):
            continue
        if k == "bank_top_min_width_m" and heights == "ground":
            continue
        if k == "valley_search_m" and not valleys:
            continue
        v, source = PARAMS[k]
        if not source.startswith("prior"):
            raise ValueError(f"{k} is listed as a prior but its source is {source!r}")
        n += len(v) if isinstance(v, tuple) else 1
        out.append(f"`{k}`")
    for what, count in other.items():
        n += count
        out.append(f"{count} {what}")
    if water != "present" and field in ("open_water_fraction", "site_fraction[class]"):
        n += _NATURAL
        out.append(f"{_NATURAL} rules for what counts as dug")
    return n, out


def store_priors(field: str, m: dict) -> tuple[int, list[str]]:
    """Use the cut's settings. Stores predating the heights option used ground."""
    return priors(
        field, m["water"], valleys="valleys" in m.get("call", {}).get("more", ()),
        width_rule=m.get("width_rule") or "hey", heights=m.get("heights") or "ground",
        beds=m.get("beds") or "even",
    )


def faults(m: dict) -> list[str]:
    period = sorted({p for v in m["fields"].values() for p in v.get("period", [])})
    out = [f"Climate is one average year ({', '.join(period)}). Terrain, coast and geology are today's.",
           "Soil depth and base status come from rules, not a soil survey."]
    hab, britain = m["habitat"], m["region"] == "britain"
    if hab:
        out += [f"Terrain pixels are {hab['pixel_m']:.0f} m, so channels and strips are placed no better than that; their areas are exact.",
                "The level of `wetness[class]` rests on assumed transmissivities. `wetness_rescaled[class]` keeps the pattern at the level of the class values, which are assumed too.",
                "Wetness ignores drains."]
        if m["res"] < 1000:
            out.append("Water, and trees that live by it, are for cells of 1 km: in smaller ones a valley floor does not share the water table of its slopes, which are other cells, and stands too dry, on the Humber by 0.34 m at 100 m and 0.44 at 50.")
        if hab["terrain"] == "os_terrain50_smooth":
            out.append("Heights are smoothed from a map with one every 50 m: a smaller cell shows no shape that map lacks. Cells under 100 m are for looking at, until heights come from lidar. Steepness is measured over 50 m, so the steepest ground is missed: in a box of the Lakes lidar has 15.5 % over 30 degrees at 20 m and 13.0 at 50. Rock, drift, soil and climate are coarser still.")
        if hab["terrain"] == "ea_lidar":
            out.append("Heights are from lidar: crags are read better, but banks and ditches steer the water. On drained plains the usual floodplain rule then loses much of the floodplain, 29 points of a box on the Humber, and the ground is a fifth wetter. Steepness is over one pixel, so more is steep than in stores from the 50 m map.")
        if hab["terrain"].startswith("os_terrain50"):
            out.append("Water drains across the sea where OS Terrain 50 has sea tiles, so drained areas offshore mean nothing.")
        if britain:
            out += ["Straight floodplain edges remain on drained flats, because the rule follows flow paths and those follow ditches.",
                    "On bare chalk about half the channels still have no mapped water beside them on the Berkshire and Marlborough Downs."]
            if m["water"] == "present":
                out.append("Drainage ditches count as rivers and get a riverbank.")
        else:
            out.append("Rivers bring no water from outside the box.")
    if "copernicus_glo30" in m["sources"]:
        out.append("Terrain heights include trees and buildings.")
    if m["fields"]["base_status"]["status"] == "missing":
        out.append("There is no geology.")
    if hab and (cut := hab.get("cut_off_rivers", {}).get("cells")):
        out.append(f"{cut} cells hold a river cut off from part of its catchment by the edge of the cut, so it comes out too small.")
    if m["water"] == "wild" and britain:
        out.append("Natural lakes with a dam are given back at the size surveyed about 1904, good to about a quarter; the survey missed its mark against today's map twice. Where a dam had raised the lake much, its old shore is a guess (`dammed_lake`).")
    if m["water"] != "present" and britain:
        out += ["Dug water is recognised by name, form and shape. Unnamed natural pools in lowlands are lost, and unnamed upland reservoirs may stay.",
                "Removed reservoirs leave their flat surface as land. Old river courses are not restored."]
    if britain:
        out.append("Britain only: Northern Ireland, the Isle of Man and the Channel Islands have no terrain here and read as sea.")
    return out


def render(m: dict) -> str:
    x0, y0, x1, y1 = m["bounds"]
    lic = m["licence"]
    lines = [
        f"# Ground tiles, {m['region']}, {m['res']:.0f} m, {m['water']} water", "",
        f"Cut by wold {m['wold']} under the `{m['profile']}` profile. Format `{m['format']}`. {m['shape'][0]} x {m['shape'][1]} cells, "
        f"{m['crs']}, x {x0:.0f} to {x1:.0f}, y {y0:.0f} to {y1:.0f}. {len(m['blocks'])} files, "
        f"{sum(b['bytes'] for b in m['blocks']) / 1e6:.1f} MB.", "",
        "**Not published.** This card describes a local build.", "",
        "## Licence", "", f"**{lic['name']}** (because of {', '.join(lic['because'])}). Full terms: `LICENCE.md`.", "",
        *[f"- {t}" for t in lic["restrictions"]], *([""] if lic["restrictions"] else []),
        "## Fields", "",
        *(["Bank heights use the fit to the Environment Agency River Habitat Survey (OGL v3).", ""] if m.get("heights") == "water" else []),
        *(["Bankfull widths use the fit to the Environment Agency River Habitat Survey (OGL v3).", ""] if m.get("width_rule") == "rhs" else []),
        "Priors counts the assumed numbers behind a field. Coverage is the share of land cells with a value.", "",
        "| Field | Units | Coverage | Land cells without | Priors | Sources |", "|---|---|---|---|---|---|",
    ]
    detail = []
    for k, v in m["fields"].items():
        n, what = store_priors(k, m)
        src = ", ".join(sorted(v["sources"])) or "none"
        cover = "missing" if v["status"] == "missing" else f"{100 * v['land_coverage']:.2f} %"
        lines.append(f"| `{k}` | {v['units']} | {cover} | {v.get('land_cells_missing', '')} | {n or ''} | {src} |")
        if n:
            detail.append(f"- `{k}` ({n}): {', '.join(what)}.")
    if m["classes"]:
        n = len(m["classes"]) * len(CLASS_KEYS)
        detail.append(f"- Class values in the manifest ({n}): {', '.join(CLASS_KEYS)} for {len(m['classes'])} classes.")
    lines += ["", "## Priors", "", *detail, "", "## Sources", "", "| Source | Version | Licence |", "|---|---|---|"]
    lines += [f"| {v['title']} (`{s}`) | {v['version']} | {v['licence']['name']} |" for s, v in m["sources"].items()]
    lines += ["", "Attribution:", "", *[f"- {v['licence']['attribution']}" for v in m["sources"].values()], "", "## Known faults", ""]
    lines += [f"- {t}" for t in faults(m)]
    return "\n".join(lines) + "\n"


def write(root) -> Path:
    """Write CARD.md beside the manifest in a profile directory."""
    root = Path(root)
    (root / "CARD.md").write_text(render(json.loads((root / "manifest.json").read_text())))
    return root / "CARD.md"
