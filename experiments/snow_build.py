"""Building. Run with a directory of build-only grid and basin exports."""

import calendar
import csv
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyproj import Transformer
from day_rain import WET, rain as daily_rain
from day_spread import WINTER as RAIN_MONTHS
from snow_days import ROOT, YEARS, winter
from snow_drifts import engine_basins, terrain_lift
from snow_stations import DENSITY, LEAST_DAYS, LEAST_MONTHS, WINTER, days, depths, group

from wold.engine import water as w
from wold.engine.params import VALUE
from wold.sources.climate import day_length


INTEGRATION_SNOW = {"snow": "drifts_wet", "snow_transfer": 0.7}
TRANSFERS = (w.SNOW_TRANSFER, INTEGRATION_SNOW["snow_transfer"])
TO_GEO = Transformer.from_crs(27700, 4326, always_xy=True)


def daylight_scale(x, y):
    lat = TO_GEO.transform(x, y)[1]
    return day_length(np.atleast_1d(lat)) / 12


def lift_at(terrain, east, north):
    """Sample the 1 km cell containing a station or the centre of a 5 km square."""
    if terrain is None:
        return None
    col = np.floor_divide(east, 1000).astype(int)
    row = terrain.shape[0] - 1 - np.floor_divide(north, 1000).astype(int)
    return terrain.flat[np.ravel_multi_index((row, col), terrain.shape)]


def grid(folder, tapered_transfer=None, *, drift_melt=None, spare_thaw=False, daylight=False, rain_heat=False, weighted=None, terrain=None, excess_wind=False):
    if sum((tapered_transfer is not None, drift_melt is not None, spare_thaw, daylight, rain_heat, weighted is not None)) > 1:
        raise ValueError("choose one grid trial at a time")
    with np.load(folder / "haduk_5km_build.npz") as f:
        allowed = {
            r["square_100km"]
            for r in csv.DictReader(open(ROOT / "checks/data/haduk_split.csv"))
            if r["part"] == "build"
        }
        blocks = np.array(
            [
                f"{int(e // 1e5)}_{int(n // 1e5)}"
                for e, n in zip(f["e"], f["n"], strict=True)
            ]
        )
        if not set(blocks) <= allowed or len(blocks) != 3893:
            raise ValueError("expected build squares only")
        scale = daylight_scale(f["e"], f["n"]) if daylight else None
        lift = lift_at(terrain, f["e"], f["n"])
        z = f["height"].astype(float)
        t, p = (f[k].astype(float).reshape(-1, len(z)) for k in ("tas", "rainfall"))
        seen = winter(f["snowLying"].astype(float)).mean(0)
    assert all(np.isfinite(x).all() for x in (z, t, p, seen))
    bands = np.digitize(z, [200, 400])
    exposure = w.snow_exposure(z, lift, excess_wind=excess_wind)
    rule = w.PatchRule(
        VALUE["melt_open"], w.SNOW_RELIEF_MM, 0.0, w.DAY_SPREAD, w.SNOW_LEAST_MM
    )
    taper = tapered_transfer is not None
    arms = (
        [("drifts_wet", tapered_transfer)]
        if taper
        else [
            ("drifts", 0.6),
            ("drifts_bursts", 0.6),
            *(("drifts_wet", x) for x in (*TRANSFERS, 0.65, 0.75)),
        ]
    )
    if weighted:
        arms = [(weighted, x) for x in TRANSFERS]
    elif daylight:
        arms = [("drifts_wet", w.SNOW_TRANSFER)]
    elif spare_thaw:
        arms = [("drifts_wet", x) for x in TRANSFERS]
    elif drift_melt is not None or rain_heat:
        arms = [("drifts_wet", INTEGRATION_SNOW["snow_transfer"])]
    for seed in range(3):
        for name, transfer in arms:
            weather, _ = w.drift_weather(name, len(t), seed)
            cover, liquid, store = w.snow_patches(
                t, p, transfer * exposure, exposure, weather, rule, taper, 1.0 if drift_melt is None else drift_melt, spare_thaw, scale, rain_heat
            )
            np.testing.assert_allclose(
                (p - liquid).sum(0), store[-1], atol=1e-7, rtol=0
            )
            ratio = winter(cover.reshape(-1, 12, len(z))).mean(0) / np.maximum(
                seen, 0.1
            )
            if weighted or daylight or taper or spare_thaw or (
                name == "drifts_wet" and transfer == INTEGRATION_SNOW["snow_transfer"]
            ):
                omitted = np.array(
                    [
                        [
                            np.median(ratio[(bands == i) & (blocks != b)])
                            for i in range(3)
                        ]
                        for b in sorted(set(blocks))
                    ]
                )
                print(
                    "omit one square", omitted.min(0).round(4), omitted.max(0).round(4)
                )
            print(
                seed,
                name,
                transfer,
                np.round([np.median(ratio[bands == i]) for i in range(3)], 4),
                flush=True,
            )


def persistence(folder):
    """Compare wet-day transitions with the same monthly rain at each build station."""
    base = folder / "midas-build/midas/daily-rain"
    with open(ROOT / "checks/data/midas_split.csv") as stream:
        allowed = {
            r["src_id"].zfill(5) for r in csv.DictReader(stream) if r["part"] == "build"
        }
    draws = [
        w.snow_days_weather(12 * len(YEARS), seed, persistence=w.SNOW_WET_PERSIST)[0]
        for seed in range(3)
    ]
    stations = []
    for path in sorted(base.iterdir()):
        if path.name[:5] not in allowed - {"01086"}:
            continue
        months = {}
        for date, value in sorted(daily_rain(path).items()):
            if date.year in YEARS and date.month in RAIN_MONTHS:
                k = 12 * (date.year - YEARS.start) + date.month - 1
                months.setdefault(k, []).append(value)
        transitions = []
        for k, values in months.items():
            n = len(values)
            year, month = divmod(k, 12)
            if (
                n != calendar.monthrange(YEARS[year], month + 1)[1]
                or n != draws[0].days[k]
                or not sum(values)
            ):
                continue
            wet = (
                np.array([values, *(d.rain[k, :n] * sum(values) for d in draws)]) >= WET
            )
            transitions.append(
                np.stack([wet[:, :-1].sum(1), (wet[:, :-1] & wet[:, 1:]).sum(1)])
            )
        if len(transitions) >= 20:
            before, both = np.sum(transitions, axis=0)
            stations.append(both / before)
    print("wet after wet", len(stations), np.mean(stations, axis=0))


def stations(folder, tapered_transfer=None, *, draws=None, hidden=False, drift_melt=1.0, spare_thaw=False, daylight=False, rain_heat=False, terrain=None, excess_wind=False, only=None):
    """Snow lying at the open stations. `only` takes a station and its number of snow readings in each month, and says which months to score."""
    arms = (
        [(tapered_transfer, False), (tapered_transfer, True)]
        if tapered_transfer is not None
        else [(x, False) for x in TRANSFERS]
    )
    if daylight:
        arms = [(w.SNOW_TRANSFER, False)]
    elif rain_heat:
        arms = [(INTEGRATION_SNOW["snow_transfer"], False)]
    base = folder / "midas-build"
    where = {p.name[:5]: p.name for p in (base / "midas/daily-weather").iterdir()}
    with np.load(base / "haduk_5km_build_stations_rainfall.npz") as f:
        assert np.array_equal(f["years"], list(YEARS))
        rain = {
            key: f["rainfall"][..., i].astype(float).ravel()
            for i, key in enumerate(f["src_id"])
        }
    results = {}
    with open(ROOT / "checks/data/midas_split.csv") as stream:
        for r in csv.DictReader(stream):
            key = r["src_id"].zfill(5)
            if (
                r["part"] != "build"
                or not group(r)
                or key == "01086"
                or key not in where
            ):
                continue
            path = base / "midas/daily-temperature" / where[key]
            if not path.exists():
                continue
            air = [[] for _ in range(12 * len(YEARS))]
            have = [[] for _ in air]
            for d, v in days(path).items():
                if d.year in YEARS:
                    air[12 * (d.year - YEARS.start) + d.month - 1].append(v)
            for (y, m, _), v in depths(
                base / "midas/daily-weather" / where[key]
            ).items():
                if y in YEARS:
                    have[12 * (y - YEARS.start) + m - 1].append(v)
            t = np.array([np.mean(v) if len(v) >= LEAST_DAYS else np.nan for v in air])
            p = rain[key]
            ok = (
                np.array(
                    [
                        k % 12 + 1 in WINTER and len(v) >= LEAST_DAYS
                        for k, v in enumerate(have)
                    ]
                )
                & np.isfinite(t)
                & np.isfinite(p)
            )
            if only is not None:
                ok &= only(key, np.array([len(v) for v in have]))
            if ok.sum() < LEAST_MONTHS:
                continue
            t = np.where(
                np.isfinite(t), t, np.tile(np.nanmean(t.reshape(-1, 12), 0), len(YEARS))
            )
            if not np.isfinite(t).all():
                continue
            observed = np.array(
                [q for k in np.flatnonzero(ok) for q in have[k] if q >= 1]
            )
            lift = lift_at(terrain, float(r["x"]), float(r["y"]))
            exposure = w.snow_exposure(float(r["height_m"]), lift, excess_wind=excess_wind)
            scale = daylight_scale(float(r["x"]), float(r["y"])) if daylight else None
            for seed in range(3):
                if draws is None:
                    weather, _ = w.snow_days_weather(
                        len(t), seed, persistence=w.SNOW_WET_PERSIST
                    )
                else:
                    weather = draws(key, seed) if callable(draws) else draws[seed]
                seen = 7 * np.mean(
                    [
                        weather.days[k] * np.mean(np.array(have[k]) >= 1)
                        for k in np.flatnonzero(ok)
                    ]
                )
                pair = []
                for transfer, taper in arms:
                    unit = np.ones((1, 1, 1))
                    cover, _, depth = w.snow_step(
                        t[None, None],
                        np.nan_to_num(p)[None, None, None],
                        unit * VALUE["melt_open"],
                        unit * transfer * exposure,
                        w.SNOW_RELIEF_MM,
                        unit * 0,
                        unit * 0,
                        np.array([True]),
                        weather,
                        taper,
                        drift_melt=drift_melt, spare_thaw=spare_thaw,
                        thaw_scale=scale, rain_heat=rain_heat,
                        level=w.wet_level(np.nan_to_num(p), weather.days)[None, None] if hidden else None,
                    )
                    counts = cover.ravel()[ok]
                    cm = np.average(depth.ravel()[ok], weights=counts) * 100 / DENSITY
                    pair.append([7 * counts.mean(), cm])
                    results.setdefault((group(r), seed, transfer, taper), []).append(
                        [seen, 7 * counts.mean(), observed.mean(), cm]
                    )
                if len(pair) > 1:
                    print("station change in days and cm", key, seed, np.diff(pair, axis=0).round(3))
    for label, rows in results.items():
        print(label, len(rows), np.round(np.median(rows, axis=0), 2))
    return results


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "snow"
    basins = folder / "BASINS.build.npz"
    flows = folder / "river_flows.csv"
    transfer = float(sys.argv[3]) if len(sys.argv) > 3 and mode not in ("terrain", "excess") else 0.7
    if mode in ("weighted", "joined", "terrain", "excess"):
        terrain = terrain_lift(sys.argv[3]) if mode in ("terrain", "excess") else None
        rule = "drifts_joined" if mode == "joined" else "drifts_spells"
        grid(folder, weighted=rule, terrain=terrain, excess_wind=mode == "excess")
        draws = [w.drift_weather(rule, 12 * len(YEARS), seed)[0] for seed in range(3)]
        stations(folder, draws=draws, terrain=terrain, excess_wind=mode == "excess")
    elif mode in ("weighted_rivers", "joined_rivers", "terrain_rivers", "excess_rivers"):
        engine_basins(
            basins, seasonal=flows, trials=[(transfer, w.SNOW_RELIEF_MM)],
            terrain=sys.argv[4] if mode in ("terrain_rivers", "excess_rivers") else None,
            excess_wind=mode == "excess_rivers",
            trial_rule="drifts_joined" if mode == "joined_rivers" else "drifts_spells",
        )
    elif mode == "rain_heat":
        grid(folder, rain_heat=True)
        stations(folder, rain_heat=True)
    elif mode in ("heat_rivers", "no_heat_rivers"):
        engine_basins(basins, seasonal=flows, trials=[(INTEGRATION_SNOW["snow_transfer"], w.SNOW_RELIEF_MM)], rain_heat=mode == "heat_rivers")
    elif mode == "daylight":
        grid(folder, daylight=True)
        stations(folder, daylight=True)
    elif mode in ("daylight_rivers", "ordinary_rivers"):
        engine_basins(basins, seasonal=flows, trials=[(w.SNOW_TRANSFER, w.SNOW_RELIEF_MM)], daylight=mode == "daylight_rivers")
    elif mode == "taper":
        grid(folder, transfer)
        stations(folder, transfer)
    elif mode == "spare":
        grid(folder, spare_thaw=True)
        engine_basins(basins, seasonal=flows, trials=[(x, w.SNOW_RELIEF_MM) for x in TRANSFERS], spare_thaw=True)
    elif mode == "spare_stations":
        stations(folder, spare_thaw=True)
    elif mode == "hollow_stations":
        stations(folder, drift_melt=float(sys.argv[3]))
    elif mode == "hollows":
        multiplier = float(sys.argv[3])
        grid(folder, drift_melt=multiplier)
        engine_basins(basins, seasonal=flows, trials=[(INTEGRATION_SNOW["snow_transfer"], w.SNOW_RELIEF_MM)], drift_melt=multiplier)
    elif mode == "retention":
        engine_basins(basins, seasonal=flows, trials=[(0.7, w.SNOW_RELIEF_MM)], retention=float(sys.argv[3]))
    elif mode == "taper_rivers":
        engine_basins(
            basins, seasonal=flows, trials=[(transfer, w.SNOW_RELIEF_MM)], taper=True
        )
    elif mode == "snow":
        grid(folder)
        stations(folder)
        persistence(folder)
    elif mode == "rivers":
        engine_basins(
            basins, seasonal=flows, trials=[(x, w.SNOW_RELIEF_MM) for x in TRANSFERS]
        )
    elif mode == "relief":
        engine_basins(
            basins, seasonal=flows, trials=[(0.7, 120.0), (0.7, 480.0)], controls=False
        )
    elif mode == "spells":
        # Sensitivity only. The engine reads this probability before calling the compiled kernel.
        with patch.object(w, "SNOW_WET_PERSIST", 0.6):
            grid(folder)
            stations(folder)
            persistence(folder)
            engine_basins(
                basins,
                seasonal=flows,
                trials=[(0.65, w.SNOW_RELIEF_MM)],
                controls=False,
            )
    else:
        raise ValueError(mode)
