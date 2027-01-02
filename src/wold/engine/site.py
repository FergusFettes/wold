"""Places for the engine: single cells of tile stores."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import fields as members
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..habitat import P as HABITAT
from ..sources.climate import USUAL, asked_by
from ..store import fetch, load_manifest
from .core import BANK, FLOODED, Places
from .held import PERCH_DEPTH_M, PERCH_LEAKS, PERCH_MIDDLE, lets_through, perch_shares
from .params import (
    COARSE_RAIN_MM,
    COVER_TEXTURE,
    HILL_PEAT_MM,
    HILL_PEAT_SLOPE,
    NITROGEN,
    NITROGEN_COVER,
    NITROGEN_ROCK,
    PEAT_DEPTH,
    PEAT_LOW,
    RIVER_LAID,
    ROCK_TEXTURE,
    SQUARE_M,
    THIN,
)


def texture(rock: str, cover: str, habitat: str) -> str:
    if habitat in ("riverbank", "floodplain"):
        return RIVER_LAID
    return COVER_TEXTURE.get(cover) or ROCK_TEXTURE[rock]


def nitrogen(p: Places, covers, rocks) -> np.ndarray:
    """Nitrogen plants can take up on ground never farmed, kg N/ha a year: (places, habitats, 3), low, middle and high."""
    def kind(j, habitat):
        if p.bog is not None and np.ndim(p.bog) == 2 and p.bog[j, p.habitats.index(habitat)]:
            return "bog"
        if covers[j] == "peat":
            return "bog" if p.bog is not None and np.any(p.bog[j]) else "fen"
        return "river" if habitat in ("riverbank", "floodplain") else NITROGEN_COVER.get(covers[j]) or NITROGEN_ROCK.get(rocks[j], "unknown")
    return np.array([[NITROGEN[kind(j, h)] for h in p.habitats] for j in range(len(p.names))], float)


TEXTURE_RULES = ("lookup", "named", "clay_first")
PEAT_RULES = ("mapped", "hill")
DEPTH_RULES = ("slope", "mapped")


def hill_peat(spare, slope) -> np.ndarray:
    """Share of a square that is hill peat, from yearly rain over evaporation, mm, and its mean slope, degrees."""
    (dry, wet), (flat, steep) = HILL_PEAT_MM, HILL_PEAT_SLOPE
    return np.clip((np.asarray(spare, float) - dry) / (wet - dry), 0, 1) * np.clip((steep - np.asarray(slope, float)) / (steep - flat), 0, 1)


def peat_depth(elevation, mapped) -> np.ndarray:
    """Depth, m, of the peat on a square that has some: from its height over the sea, m, and whether the geology maps it as peat."""
    return np.asarray(PEAT_DEPTH)[np.where(np.asarray(elevation) < PEAT_LOW, 0, np.where(mapped, 1, 2))]


def _peaty(share: float, area: np.ndarray, wetness: np.ndarray, habitats: list[str]) -> np.ndarray:
    """Which habitats that share of the land falls on: whole ones, the wettest first, off the river's ground and the steep."""
    out, filled = np.zeros(len(habitats), bool), 0.0
    for h in np.argsort(-np.nan_to_num(wetness), kind="stable"):
        if habitats[h] in ("riverbank", "floodplain", "steep") or not area[h] > 0:
            continue
        out[h] = filled + area[h] / 2 < share
        filled += area[h]
    return out


def named(first: str, coarsest: str, rain: float) -> str | None:
    """Topsoil from what the soil parent material map names: the coarsest where it is wet, else the first. None where it names none."""
    k = coarsest if rain > COARSE_RAIN_MM else first
    return None if k == "unknown" else k


def clay_first(usual: str | None, first: str, clay: float) -> str | None:
    """Keep an explicit fine name. Where only the clay flag survives, assume clay loam.
    Leave peat, varied ground and other unnamed textures to the ordinary lookup."""
    if usual is None or clay != 1:
        return usual
    return first if first in ("clay", "clay_loam") else "clay_loam"


def mapped_depth(depth: np.ndarray, depth_class: str, cover: str, habitats: Sequence[str]) -> np.ndarray:
    """Scale mineral slope soil depths by the soil parent material map's depth class, keeping peat, riverbanks, floodplains and water as stored."""
    out = np.asarray(depth, float)
    if cover == "peat":
        return out
    most = HABITAT["soil_max_m"]
    scale = THIN.get(depth_class, most) / most
    if scale == 1.0:
        return out
    return np.where(np.isin(habitats, ("water", *FLOODED)), out, out * scale)


def read(stores: list, points: list[tuple[str, float, float]], profile: str = "open", texture_rule: str = "named", peat_rule: str = "mapped", evaporation: str = USUAL, depth_rule: str = "slope") -> tuple[Places, dict]:
    """`texture_rule` says where topsoil texture comes from: "named", by the soil parent material map with the lookup for what it
    leaves out, or "lookup", by cover and rock alone. "clay_first" favours clay where the map also names lighter soil.
    Riverbanks and floodplains are always river-laid.
    `peat_rule` "hill" adds the peat that `hill_peat` expects to what the geology maps.
    `depth_rule` "mapped" scales mineral slope soil depths by the store's `depth_class`, leaving peat, riverbanks and floodplains unchanged; "slope" keeps the stored slope-only depth.
    `evaporation`: which of the store's the fields have as `pet`, and tells bog from fen (sources.climate.EVAPORATION).

    The cell holding each (name, x, y), from the store beside it in `stores`, and its fields. Open water
    has no soil and is left out of the areas."""
    def cells():
        for root, (name, x, y) in zip(stores, points, strict=True):
            m = load_manifest(root, profile)
            res = m["res"]
            x0, y0 = math.floor(x / res) * res, math.floor(y / res) * res
            if res < SQUARE_M:
                b = m["bounds"]
                around = [max(math.floor(x / SQUARE_M) * SQUARE_M, b[0]), max(math.floor(y / SQUARE_M) * SQUARE_M, b[1])]
                around += [min(around[0] // SQUARE_M * SQUARE_M + SQUARE_M, b[2]), min(around[1] // SQUARE_M * SQUARE_M + SQUARE_M, b[3])]
                wide.append(plain_width(fetch(around, profile, root).fields["site_fraction[class]"], m, res, around)[0, 0])
            yield root, name, m, {k: v[0, 0] for k, v in asked_by(fetch([x0, y0, x0 + res, y0 + res], profile, root).fields, evaporation).items()}

    wide = []
    p, f = _places(cells(), texture_rule, peat_rule, depth_rule)
    if wide and len(wide) != len(points):
        raise ValueError(f"stores of cells under {SQUARE_M} m and of larger ones cannot be read together")
    return (replace(p, plain_m=np.array(wide)) if wide else p), f


def plain_width(share, manifest, res: float, bounds) -> np.ndarray:
    """Width of the floodplain along its stream, m, for each cell of `bounds`: its share of the land of the whole square of SQUARE_M the cell lies in, one
    stream to a square. `share` is site_fraction[class], (rows, columns, classes)."""
    names = [c["name"] for c in manifest["classes"]]
    plain, land = share[..., names.index("floodplain")], share[..., [not c["treeless"] for c in manifest["classes"]]].sum(-1)
    row = ((bounds[3] - (np.arange(share.shape[0]) + 0.5) * res) // SQUARE_M).astype(int)
    col = ((bounds[0] + (np.arange(share.shape[1]) + 0.5) * res) // SQUARE_M).astype(int)
    r, c = np.unique(row, return_inverse=True)[1], np.unique(col, return_inverse=True)[1]
    total = np.zeros((2, r.max() + 1, c.max() + 1))
    for i, v in enumerate((plain, land)):
        np.add.at(total[i], (r[:, None], c[None]), np.nan_to_num(v))
    return SQUARE_M * (total[0] / np.maximum(total[1], 1e-9))[r[:, None], c[None]]


def read_cells(store: str | Path, bounds: Sequence[float], rows: Sequence[int] | np.ndarray, columns: Sequence[int] | np.ndarray, profile: str = "open", texture_rule: str = "named", peat_rule: str = "mapped", evaporation: str = USUAL, depth_rule: str = "slope") -> tuple[Places, dict]:
    """As `read`, for many cells of one store: `rows` and `columns` count from the north-west corner of `bounds`."""
    m, fields = load_manifest(store, profile), asked_by(fetch(bounds, profile, store).fields, evaporation)
    p, f = _places(((store, f"{i}_{j}", m, {k: v[i, j] for k, v in fields.items()}) for i, j in zip(rows, columns, strict=True)), texture_rule, peat_rule, depth_rule)
    if m["res"] >= SQUARE_M:
        return p, f
    return replace(p, plain_m=plain_width(fields["site_fraction[class]"], m, m["res"], bounds)[np.asarray(rows), np.asarray(columns)]), f


def parted(p: Places, parts: list[tuple[np.ndarray, float, float]]) -> Places:
    """The places with each kind of dry land split in free ground and ground over a tight layer side by side. Each part is its share of that land, (places,), the
    depth (m) of the layer that lets little water down, and the mm a day it does let down. Names of ground over a layer end in `, tight 1` and on.
    Riverbank, floodplain, bog and fen stay whole. Any `perch` and `perch_leak` the places already carry are replaced by these parts."""
    shares = np.stack([np.broadcast_to(s, len(p.names)) for s, _, _ in parts])
    if not np.isfinite(shares).all() or (shares < 0).any() or (shares.sum(0) > 1 + 1e-9).any():
        raise ValueError("shares of tight ground must lie in 0 to 1 and add up to no more than 1")
    wet = np.zeros(len(p.names), bool)
    for peat in (p.bog, p.fen):
        if peat is not None:
            wet |= np.asarray(peat, bool).reshape(len(p.names), -1).any(1)
    dry = ~np.isin(p.habitats, (BANK, "floodplain")) & ~wet[:, None]
    share = np.where(dry, shares[..., None], 0.0)
    out = {}
    for f in members(p):
        v = getattr(p, f.name)
        if isinstance(v, np.ndarray) and v.shape == p.area.shape:
            out[f.name] = np.concatenate([v] * (len(parts) + 1), 1)
    out["area"] = np.concatenate([p.area * (1 - share.sum(0)), *(p.area * s for s in share)], 1)
    layer = lambda k: np.concatenate([np.zeros(p.area.shape), *(np.where(dry, q[k], 0.0) for q in parts)], 1)  # noqa: E731
    names = p.habitats + [f"{h}, tight {i + 1}" for i in range(len(parts)) for h in p.habitats]
    return replace(p, **out, habitats=names, perch=layer(1), perch_leak=layer(2))


def perched(p: Places, middle: float = PERCH_MIDDLE[1], cover: Sequence[str] | None = None) -> Places:
    """The places with dry land parted by the layer of `held.perch_shares`, at its depth and leaks, by each place's mean slope.
    Needs `slope`, rise over run, and the `to_channel` the engine's layer asks for. Ground the rule leaves free stays as it was,
    but any `perch` layer the places already carry is replaced by this one, not kept beside it.
    Bare chalk gets no layer. Where the places name chalk as their rock, `cover` must name the loose deposit over each: `read`'s fields have it."""
    if p.slope is None:
        raise ValueError("ground over a layer needs `slope`, rise over run")
    slope = np.broadcast_to(np.asarray(p.slope, float), p.area.shape)
    if not np.isfinite(slope).all():
        raise ValueError("ground over a layer needs finite slope")
    total = p.area.sum(1)
    tan = np.divide((slope * p.area).sum(1), total, out=np.zeros_like(total), where=total > 0)
    shares = perch_shares(tan, middle)
    if p.rock is not None and "chalk" in p.rock:
        if cover is None or len(cover) != len(p.names):
            raise ValueError("a layer under chalk needs `cover`, the loose deposit over each place")
        shares = np.where(lets_through(p.rock, cover), 0.0, shares)
    return parted(p, [(s, PERCH_DEPTH_M, leak) for s, leak in zip(shares, PERCH_LEAKS, strict=True)])


def _places(cells, texture_rule: str, peat_rule: str, depth_rule: str = "slope") -> tuple[Places, dict]:
    if texture_rule not in TEXTURE_RULES:
        raise ValueError(f"unknown texture rule {texture_rule!r}; choose from {TEXTURE_RULES}")
    if peat_rule not in PEAT_RULES:
        raise ValueError(f"unknown peat rule {peat_rule!r}; choose from {PEAT_RULES}")
    if depth_rule not in DEPTH_RULES:
        raise ValueError(f"unknown depth rule {depth_rule!r}; choose from {DEPTH_RULES}")
    rows, out, names = [], [], []
    for root, name, m, f in cells:
        names.append(name)
        if "height_over_stream[class]" not in f:
            raise ValueError(f"{root}: no height_over_stream[class]; cut the store again")
        classes = m["classes"]
        area = np.where([c["treeless"] for c in classes], 0.0, f["site_fraction[class]"])
        if not area.sum() > 0:
            raise ValueError(f"{name}: no land in the cell")
        called = lambda k, m=m, f=f: m["fields"][k]["enum"][int(np.nan_to_num(f[k]))] if k in f else "unknown"  # noqa: E731, a store of a land with no such map
        rock, cover = called("bedrock_class"), called("superficial_class")
        own = None
        if texture_rule != "lookup":
            if "texture_first" not in m["fields"]:
                raise ValueError(f"{root}: no texture_first; cut the store again, or ask for texture_rule='lookup'")
            first = called("texture_first")
            own = named(first, called("texture_coarsest"), float(np.sum(f["pr"])))
            if texture_rule == "clay_first":
                if "clay_named" not in f:
                    raise ValueError(f"{root}: clay_first needs clay_named")
                own = clay_first(own, first, f["clay_named"])
        soil_depth = f["soil_depth[class]"]
        if depth_rule == "mapped":
            if "depth_class" not in m["fields"] or "depth_class" not in f:
                raise ValueError(f"{root}: depth_rule='mapped' needs depth_class")
            soil_depth = mapped_depth(soil_depth, called("depth_class"), cover, [c["name"] for c in classes])
        rows.append((area / area.sum(), soil_depth, f["height_over_stream[class]"], [c["wetness"] for c in classes],
                     [own if own and c["name"] not in ("riverbank", "floodplain") else texture(rock, cover, c["name"]) for c in classes]))
        out.append(f | {"rock": rock, "cover": cover})
    area, depth, height, wet, tex = (np.stack(v) for v in zip(*rows, strict=True))
    fields = {k: np.stack([np.asarray(f[k]) for f in out]) for k in out[0] if all(k in f for f in out)}
    # A bog lives on rain alone, so it needs more rain than evaporation; other peat is fen. Prior.
    bog, fen = np.zeros(len(names), bool), np.zeros(len(names), bool)
    if "pr" in fields and "pet" in fields:
        bog = (fields["cover"] == "peat") & (fields["pr"].sum(-1) > fields["pet"].sum(-1))
        fen = (fields["cover"] == "peat") & ~bog
    # Ordnance Datum is the mean sea level at Newlyn, 1915 to 1921. The tide reaches squares that hold tidal water, and squares under the sea, which
    # only walls and pumps keep dry. `elevation` counts the tidal water, at about 0 m, with the land. Where it lies, the stream runs out at the sea.
    sea = None
    if {"elevation", "land_fraction"} <= set(fields):
        land, stands = fields["land_fraction"], (area * height).sum(-1)
        under = stands - fields["elevation"] / np.where(land > 0, land, np.nan)
        sea = np.where(land < 1, np.minimum(under, 0.0), np.where(fields["elevation"] < 0, under, np.nan))
    if peat_rule == "hill":
        share = hill_peat(fields["pr"].sum(-1) - fields["pet"].sum(-1), fields["slope"])
        on = np.stack([_peaty(share[j], area[j], fields["wetness[class]"][j], [c["name"] for c in classes]) for j in range(len(names))])
        on &= (fields["cover"] != "peat")[:, None]
        tex = np.where(on, COVER_TEXTURE["peat"], tex)
        bog = bog[:, None] | on
    elev = fields["elevation"].astype(float) if "elevation" in fields else None
    hl = np.where(area > 0, fields["hill_lift[class]"], 0.0).astype(float) if "hill_lift[class]" in fields else None
    return Places(names, [c["name"] for c in classes], area.astype(float), depth.astype(float),
                  height.astype(float), wet.astype(float), tex, bog=bog, fen=fen, sea=sea, rock=[str(k) for k in fields["rock"]], elevation=elev, hill_lift=hl), fields | {"classes": classes}
