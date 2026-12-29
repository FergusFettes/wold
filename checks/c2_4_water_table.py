"""2.4 The water table under open land against hand-dipped English boreholes, 1991 to 2020 (experiments/wells.yaml)."""

import csv
import warnings

import numpy as np

from wold.engine import Engine, Places, Record, Weather

CHECK = dict(
    id="2.4", mark="summer table under 1 m, 1 to 3 m or deeper: right more often than always saying the commonest; middle yearly swing of each rock with ten wells or more within a factor of 1.5",
    data=["checks/data/wells.npz", "checks/data/wells.csv", "checks/data/wells_place.csv"],
    licence="Open Government Licence v3, Environment Agency (levels) and Met Office HadUK-Grid (climate); TerraClimate, CC BY 4.0 (years)",
    kind="split", parts=["build", "test", "sealed"], expected="fails as it stands; a table by rock mends the swing (experiments/channel_months.yaml)", levels=["full"], minutes=1,
)
SUMMER, WINTER = [5, 6, 7, 8], [11, 0, 1, 2]


def modelled(d, table: str = "simple", rock_table: bool = False, table_shape: str = "flat", height: np.ndarray | None = None) -> np.ndarray:
    """The table's height over the stream (m), (wells, years, months) under grass."""
    p = Places([str(i) for i in d["id"]], [str(h) for h in d["habitats"]], *(d[k] for k in ("area", "soil_depth", "height", "wetness", "texture")), bog=d["bog"], fen=d["fen"], rock=[str(r) for r in d["rock"]])
    w = d["weather"]
    r = Record(d["years"], *(d[f"year_{k}"][:, w].astype(float) for k in ("tas", "pr", "pet")))
    e = Engine(p, ["detailed"], [table], ["off"], cover="grass", rock_table=rock_table, table_shape=table_shape)
    weather = Weather(*(d[k].astype(float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    out = np.stack([e.year(weather.year(y), keep=True)["months"]["table"][0] for y in range(len(r.years))][1:], 1)
    return e.table_level((d["area"] * d["height"]).sum(1) if height is None else height, out)


def summary(level):
    """Mean of summer, mean of winter, and the middle yearly swing, from months by year; years with 8 months or more."""
    level = np.where((~np.isnan(level)).sum(-1, keepdims=True) >= 8, level, np.nan)
    return np.nanmean(level[..., SUMMER], (1, 2)), np.nanmean(level[..., WINTER], (1, 2)), np.nanmedian(np.nanmax(level, -1) - np.nanmin(level, -1), 1)


def pumped(level) -> np.ndarray:
    """Likely pumped or otherwise not free, by the record's shape alone."""
    year = np.nanmean(level - np.nanmean(level, -1, keepdims=True), 1)
    late = np.isin(np.nanargmax(np.where(np.isnan(year), -np.inf, year), 1), [6, 7, 8, 9, 10])
    each = np.nanmean(level, -1)
    t = np.arange(each.shape[1])
    drift = np.array([abs(np.polyfit(t[~np.isnan(v)], v[~np.isnan(v)], 1)[0]) * np.ptp(t[~np.isnan(v)]) for v in each])
    return late | (drift > 2 * summary(level)[2])


def over_stream(d, datum) -> np.ndarray:
    """The well over the stream the engine drains to: the square's height less its habitats' mean height over that stream, both from the store."""
    return np.maximum(datum - (d["cell_height"] - (d["area"] * d["height"]).sum(1)), 0)


def compare(data, rock_table: bool = False, table_shape: str = "flat", mapped: bool = False):
    """Per well of the part: measured and modelled depths (summer, winter) and swing. The well's height, and with it how far a sloped table rises
    there, is over wold's own stream; `mapped`, over the nearest mapped river, nan where that has no bed."""
    at = {r["id"]: r for r in csv.DictReader(open(data.file("wells.csv")))}
    d = np.load(data.file("wells.npz"))
    on = np.array([at[i]["part"] == data.part for i in d["id"]])
    if not on.any():
        raise FileNotFoundError(f"no {data.part} wells fetched")
    d = {k: d[k] if k in ("habitats", "years") or k.startswith("year_") else d[k][on] for k in d.files}
    datum = np.array([float(at[i]["datum"]) for i in d["id"]])
    over = over_stream(d, datum)
    if mapped:
        place = {r["id"]: r for r in csv.DictReader(open(data.file("wells_place.csv")))}
        over = np.array([float(place[i]["over_river_m"] or "nan") for i in d["id"]])
    with np.errstate(all="ignore"):
        seen = summary(d["level"].astype(float))
        made = summary(np.where(np.isnan(d["level"]), np.nan, modelled(d, rock_table=rock_table, table_shape=table_shape, height=over)))  # the same months
    depth = lambda z, s: np.maximum(np.stack([z - s[0], z - s[1]], 1), 0)  # noqa: E731
    return d, np.stack([datum - seen[0], datum - seen[1]], 1), depth(over, made), seen[2], made[2]


SWING_ROCKS = {"chalk": ["chalk"], "limestone": ["limestone"], "sandstone": ["sandstone", "conglomerate_breccia"], "young_sands": ["unconsolidated_tertiary"],
               "clay_rocks": ["mudstone_shale", "siltstone_heterolithic", "coal_bearing", "evaporite_bearing"]}
CLASSES = ("under_1m", "1_to_3m", "deeper")


def score(data, rock_table: bool, mapped: bool, table_shape: str = "flat") -> dict:
    """Over the wells whose record does not look pumped and whose nearest mapped river has a bed: the class of the summer table's depth, and the
    middle yearly swing by rock. `mapped` measures from that river, else from wold's own stream."""
    d, depth, guess, swing, swung = compare(data, rock_table, table_shape, mapped)
    place = {r["id"]: r for r in csv.DictReader(open(data.file("wells_place.csv")))}
    river = np.array([float(place[i]["over_river_m"] or "nan") for i in d["id"]])
    full = np.where((~np.isnan(d["level"])).sum(-1, keepdims=True) >= 8, d["level"].astype(float), np.nan)
    ok = ~pumped(full) & ~np.isnan(river)
    seen, made = np.digitize(depth[ok, 0], [1, 3]), np.digitize(guess[ok, 0], [1, 3])
    rock = d["rock"][ok].astype(str)
    out = {"wells": int(ok.sum()), "right": float(np.mean(seen == made)), "commonest": float(np.bincount(seen).max() / len(seen))}
    for k, name in enumerate(CLASSES):
        out |= {f"{name}_wells": int((seen == k).sum()), f"{name}_found": float(np.mean(made[seen == k] == k)), f"{name}_said": int((made == k).sum()),
                f"{name}_right_when_said": float(np.mean(seen[made == k] == k)) if (made == k).any() else None}
    for name, kinds in SWING_ROCKS.items():
        q = np.isin(rock, kinds)
        if q.sum() >= 10:
            out |= {f"swing_{name}": float(np.median(swung[ok][q]) / np.median(swing[ok][q]))}
    return out


def run(level, data):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        now, new = score(data, False, False), score(data, True, False)
        sloped = score(data, True, False, table_shape="sloped")
        river = score(data, False, True)
    fair = lambda s: all(1 / 1.5 <= v <= 1.5 for k, v in s.items() if k.startswith("swing_"))  # noqa: E731
    good = lambda s: s["right"] > s["commonest"] and fair(s)  # noqa: E731
    said = lambda s: f"{s['right']:.0%} right, swing by rock {min(v for k, v in s.items() if k.startswith('swing_')):.2f} to {max(v for k, v in s.items() if k.startswith('swing_')):.2f} of measured"  # noqa: E731
    return dict(value=now["right"], unit="share of wells in the right class of summer depth", better="higher", n=now["wells"], baseline=now["commonest"], passed=good(now),
                parts=now | {f"river_{k}": v for k, v in river.items()} | {f"by_rock_{k}": v for k, v in new.items()} | {f"sloped_{k}": v for k, v in sloped.items()},
                note=f"as it stands: {said(now)}. From mapped rivers: {said(river)}. With the table by rock: {said(new)}{', which passes' if good(new) else ''}. Sloped by rock: {said(sloped)}{', which passes' if good(sloped) else ''}")
