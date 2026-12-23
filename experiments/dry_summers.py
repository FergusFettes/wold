"""Summer water tables under the Met Office's rain and under TerraClimate's, against wells (dry_summers.yaml).

uv run python experiments/dry_summers.py STORE     about a minute"""

import csv
import importlib.util
import sys

import numpy as np
import wicken
from wet_ground import ROOT

from wold.engine import Engine, Places, Record, Weather
from wold.sources import Raw
from wold.sources.records import haduk_rain

spec = importlib.util.spec_from_file_location("c24", ROOT / "checks/c2_4_water_table.py")
c24 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c24)
SUMMER = [5, 6, 7, 8]


def departures(pr):
    """Each month over what is usual for it now, as the engine's records are made."""
    one = np.ones_like(pr)
    return Record.of([{"years": np.arange(len(pr)), "tas": one, "pr": pr, "pet": one}]).pr[:, 0]


def fens(store):
    plain = wicken.terraclimate

    def mixed(raw, lon, lat):
        t, g = plain(raw, lon, lat), haduk_rain(raw, *wicken.CELL)
        both = np.intersect1d(t["years"], g["years"])
        return {k: v[np.isin(t["years"], both)] for k, v in t.items()} | {"pr": g["pr"][np.isin(g["years"], both)]}

    for name, how in (("TerraClimate", plain), ("Met Office", mixed)):
        wicken.terraclimate = how
        years, d = wicken.levels(store, 0.0, fen=True)
        s = d[:, SUMMER].mean(1)
        y = list(years).index(2010)
        print(f"  Wicken, {name:13s} summer 2010 {d[y, 5:8].mean():.2f} m (measured 0.48) | summers since 1991: middle {np.median(s[years >= 1991]):.2f}, five deepest {np.sort(s[years >= 1991])[-5:].mean():.2f}")


def floodplain(d, h, rock):
    """Depth to the water of the floodplain itself, m, (wells, years, months) under grass: what its plants meet, held apart from the square's table."""
    p = Places([str(i) for i in d["id"]], [str(v) for v in d["habitats"]], *(d[k] for k in ("area", "soil_depth", "height", "wetness", "texture")), bog=d["bog"], fen=d["fen"], rock=[str(r) for r in d["rock"]])
    r = Record(d["years"], *(d[f"year_{k}"][:, d["weather"]].astype(float) for k in ("tas", "pr", "pet")))
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", rock_table=rock)
    weather = Weather(*(d[k].astype(float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    return np.stack([e.year(weather.year(y))["water_depth"][0, :, h] for y in range(len(r.years))][1:], 1)


def main(store: str) -> None:
    fens(store)
    at, place = ({r["id"]: r for r in csv.DictReader(open(ROOT / f"checks/data/{f}"))} for f in ("wells.csv", "wells_place.csv"))
    d = dict(np.load(ROOT / "checks/data/wells.npz"))
    h = list(d["habitats"]).index("floodplain")
    over, away = (np.array([float(place[i][k] or "nan") if i in place else np.nan for i in d["id"]]) for k in ("over_stream_m", "stream_away_m"))
    on = np.array([at[i]["part"] == "build" for i in d["id"]]) & (d["area"][:, h] > 0) & (over < 3) & (away < 250)
    d = {k: d[k] if k in ("habitats", "years") or k.startswith("year_") else d[k][on] for k in d}
    level = d["level"].astype(float)
    whole = np.isfinite(level[..., SUMMER]).sum(-1) >= 3
    full = np.where((~np.isnan(level)).sum(-1, keepdims=True) >= 8, level, np.nan)
    good = ~c24.pumped(full) & ~np.isnan(full).all((1, 2)) & (whole.sum(1) >= 15)
    raw = Raw.default(download=False)
    met = np.stack([departures(haduk_rain(raw, float(at[i]["x"]), float(at[i]["y"]), int(d["years"][0]), int(d["years"][-1]))["pr"]) for i in d["id"]], 1)
    own = {k: d[k][:, d["weather"]] for k in d if k.startswith("year_")} | {"weather": np.arange(on.sum())}
    level = np.where(np.isfinite(level), level, np.nan)
    print(f"  {good.sum()} wells on floodplains with 15 summers or more")
    ours = {}
    for name, pr in (("TerraClimate", own["year_pr"]), ("Met Office", met.astype("float32"))):
        for rock in (False, True):
            m = c24.modelled(d | own | {"year_pr": pr}, rock_table=rock)
            ours[name + (", by rock" if rock else "")] = np.where(np.isnan(level), np.nan, m)
            own_water = -floodplain(d | own | {"year_pr": pr}, h, rock)
            ours[name + (", by rock" if rock else "") + ", own water"] = np.where(np.isnan(level), np.nan, own_water)
    def yearly(v):
        s = np.where(whole, np.nanmean(v[..., SUMMER], -1), np.nan)[good]
        return s - np.nanmedian(s, 1, keepdims=True)
    seen = yearly(level)
    dry = lambda s: np.array([np.sort(v[np.isfinite(v)])[: max(int(np.isfinite(v).sum() * 0.17), 1)].mean() for v in s])  # noqa: E731
    print(f"  measured: a summer's spread {np.median(np.nanstd(seen, 1)):.2f} m, driest sixth {np.median(dry(seen)):.2f} m under the middle")
    for name, m in ours.items():
        y = yearly(m)
        like = [np.corrcoef(a[k], b[k])[0, 1] for a, b in zip(seen, y, strict=True) if (k := np.isfinite(a) & np.isfinite(b)).sum() > 10]
        print(f"  {name:22s} spread {np.median(np.nanstd(y, 1)):.2f} m, over the well's {np.median(np.nanstd(y, 1) / np.nanstd(seen, 1)):.2f}; driest sixth {np.median(dry(y)):.2f} m; follows {np.median(like):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
