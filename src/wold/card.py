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
    "site_fraction[class]": ((*_CHANNEL, *_WIDTH, "river_burn_km2", "bank_widths", "bank_min_m", "bank_max_m", "river_max_width_m",
                              "floodplain_min_km2", "steep_deg", "band_edges_m"), {}),
    "soil_depth[class]": (("soil_max_m",), {}),
    "base_status[class]": ((), {"lookup values, 16 bedrock and 12 superficial classes": 28, "weight of cover against bedrock": 1}),
    "wetness[class]": (("wet_slope_floor", "river_carve_m"), {"transmissivity by geology": 4, "fixed values for water and riverbank": 2}),
    "wetness_rescaled[class]": (("wet_slope_floor", "river_carve_m"),
                                {"transmissivity by geology": 4, "class wetness values, which set its level": 8}),
}
CLASS_KEYS = ("wetness", "flood_days", "scour", "treeless")


def priors(field: str, water: str) -> tuple[int, list[str]]:
    """How many assumed numbers a field rests on, and which."""
    names, other = PRIORS.get(field, ((), {}))
    out, n = [], 0
    for k in names:
        v, source = PARAMS[k]
        if not source.startswith("prior"):
            raise ValueError(f"{k} is listed as a prior but its source is {source!r}")
        n += len(v) if isinstance(v, tuple) else 1
        out.append(f"`{k}`")
    for what, count in other.items():
        n += count
        out.append(f"{count} {what}")
    if water == "natural" and field in ("open_water_fraction", "site_fraction[class]"):
        n += _NATURAL
        out.append(f"{_NATURAL} rules for what counts as dug")
    return n, out


FAULTS = [
    "Climate is one average year, 1981-2010. Terrain, coast and geology are today's.",
    "Water drains across the sea where OS Terrain 50 has sea tiles, so drained areas offshore mean nothing.",
    "Straight floodplain edges remain on drained flats, because the rule follows flow paths and those follow ditches.",
    "The level of `wetness[class]` rests on assumed transmissivities. `wetness_rescaled[class]` keeps the pattern at the level of the class values, which are assumed too.",
    "Wetness ignores drains.",
    "On bare chalk about half the channels still have no mapped water beside them on the Berkshire and Marlborough Downs.",
    "Soil depth and base status come from rules, not a soil survey.",
    "Terrain pixels are 50 m, so channels and strips are placed no better than that; their areas are exact.",
]
NATURAL_FAULTS = [
    "Dug water is recognised by name, form and shape. Unnamed natural pools in lowlands are lost, and unnamed upland reservoirs may stay.",
    "Removed reservoirs leave their flat surface as land. Old river courses are not restored.",
]
BRITAIN = "Britain only: Northern Ireland, the Isle of Man and the Channel Islands have no terrain here and read as sea."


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
        "Priors counts the assumed numbers behind a field. Coverage is the share of land cells with a value.", "",
        "| Field | Units | Coverage | Land cells without | Priors | Sources |", "|---|---|---|---|---|---|",
    ]
    detail = []
    for k, v in m["fields"].items():
        n, what = priors(k, m["water"])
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
    faults = FAULTS + (NATURAL_FAULTS if m["water"] == "natural" else ["Drainage ditches count as rivers and get a riverbank."])
    if m["region"] == "britain":
        lines += [f"- {t}" for t in [*faults, BRITAIN]]
    else:
        lines += [f"- {FAULTS[0]}", "- Terrain heights include trees and buildings.", "- There is no geology, and rivers bring no water from outside the box."]
    return "\n".join(lines) + "\n"


def write(root) -> Path:
    """Write CARD.md beside the manifest in a profile directory."""
    root = Path(root)
    (root / "CARD.md").write_text(render(json.loads((root / "manifest.json").read_text())))
    return root / "CARD.md"
