"""Places for the engine: single cells of tile stores."""

from __future__ import annotations

import math

import numpy as np

from ..store import fetch, load_manifest
from .core import Places
from .params import COARSE_RAIN_MM, COVER_TEXTURE, NITROGEN, NITROGEN_COVER, NITROGEN_ROCK, RIVER_LAID, ROCK_TEXTURE


def texture(rock: str, cover: str, habitat: str) -> str:
    if habitat in ("riverbank", "floodplain"):
        return RIVER_LAID
    return COVER_TEXTURE.get(cover) or ROCK_TEXTURE[rock]


def nitrogen(p: Places, covers, rocks) -> np.ndarray:
    """Nitrogen plants can take up on ground never farmed, kg N/ha a year: (places, habitats, 3), low, middle and high."""
    def kind(j, habitat):
        if covers[j] == "peat":
            return "bog" if p.bog is not None and p.bog[j] else "fen"
        return "river" if habitat in ("riverbank", "floodplain") else NITROGEN_COVER.get(covers[j]) or NITROGEN_ROCK.get(rocks[j], "unknown")
    return np.array([[NITROGEN[kind(j, h)] for h in p.habitats] for j in range(len(p.names))], float)


TEXTURE_RULES = ("lookup", "named")


def named(first: str, coarsest: str, rain: float) -> str | None:
    """Topsoil from what the soil parent material map names: the coarsest where it is wet, else the first. None where it names none."""
    k = coarsest if rain > COARSE_RAIN_MM else first
    return None if k == "unknown" else k


def read(stores: list, points: list[tuple[str, float, float]], profile: str = "open", texture_rule: str = "lookup") -> tuple[Places, dict]:
    """`texture_rule` says where topsoil texture comes from: "lookup", by cover and rock, or "named", by the soil parent material map
    with the lookup for what it leaves out. Riverbanks and floodplains are river-laid under both.

    The cell holding each (name, x, y), from the store beside it in `stores`, and its fields. Open water
    has no soil and is left out of the areas."""
    def cells():
        for root, (name, x, y) in zip(stores, points, strict=True):
            m = load_manifest(root, profile)
            res = m["res"]
            x0, y0 = math.floor(x / res) * res, math.floor(y / res) * res
            yield root, name, m, {k: v[0, 0] for k, v in fetch([x0, y0, x0 + res, y0 + res], profile, root).fields.items()}

    return _places(cells(), texture_rule)


def read_cells(store, bounds, rows, columns, profile: str = "open", texture_rule: str = "lookup") -> tuple[Places, dict]:
    """As `read`, for many cells of one store: `rows` and `columns` count from the north-west corner of `bounds`."""
    m, fields = load_manifest(store, profile), fetch(bounds, profile, store).fields
    return _places(((store, f"{i}_{j}", m, {k: v[i, j] for k, v in fields.items()}) for i, j in zip(rows, columns, strict=True)), texture_rule)


def _places(cells, texture_rule: str) -> tuple[Places, dict]:
    if texture_rule not in TEXTURE_RULES:
        raise ValueError(f"unknown texture rule {texture_rule!r}; choose from {TEXTURE_RULES}")
    rows, out, names = [], [], []
    for root, name, m, f in cells:
        names.append(name)
        if "height_over_stream[class]" not in f:
            raise ValueError(f"{root}: no height_over_stream[class]; cut the store again")
        classes = m["classes"]
        area = np.where([c["treeless"] for c in classes], 0.0, f["site_fraction[class]"])
        if not area.sum() > 0:
            raise ValueError(f"{name}: no land in the cell")
        rock, cover = (m["fields"][k]["enum"][int(np.nan_to_num(f[k]))] for k in ("bedrock_class", "superficial_class"))
        own = None
        if texture_rule == "named":
            if "texture_first" not in f:
                raise ValueError(f"{root}: no texture_first; cut the store again")
            own = named(*(m["fields"][k]["enum"][int(np.nan_to_num(f[k]))] for k in ("texture_first", "texture_coarsest")), float(np.sum(f["pr"])))
        rows.append((area / area.sum(), f["soil_depth[class]"], f["height_over_stream[class]"], [c["wetness"] for c in classes],
                     [own if own and c["name"] not in ("riverbank", "floodplain") else texture(rock, cover, c["name"]) for c in classes]))
        out.append(f | {"rock": rock, "cover": cover})
    area, depth, height, wet, tex = (np.stack(v) for v in zip(*rows, strict=True))
    fields = {k: np.stack([np.asarray(f[k]) for f in out]) for k in out[0] if all(k in f for f in out)}
    # A bog lives on rain alone, so it needs more rain than evaporation; other peat is fen. Prior.
    bog, fen = np.zeros(len(names), bool), np.zeros(len(names), bool)
    if "pr" in fields and "pet" in fields:
        bog = (fields["cover"] == "peat") & (fields["pr"].sum(-1) > fields["pet"].sum(-1))
        fen = (fields["cover"] == "peat") & ~bog
    return Places(names, [c["name"] for c in classes], area.astype(float), depth.astype(float),
                  height.astype(float), wet.astype(float), tex, bog=bog, fen=fen, rock=[str(k) for k in fields["rock"]]), fields | {"classes": classes}
