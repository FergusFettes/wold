"""Building. Run with a directory of build-only grid and basin exports."""

import csv
import sys
from pathlib import Path

import numpy as np
from snow_days import ROOT, YEARS, winter
from snow_drifts import engine_basins
from snow_stations import DENSITY, LEAST_DAYS, LEAST_MONTHS, WINTER, days, depths, group

from wold.engine import water as w
from wold.engine.params import VALUE


INTEGRATION_SNOW = {"snow": "drifts_wet", "snow_transfer": 0.7}
TRANSFERS = (w.SNOW_TRANSFER, INTEGRATION_SNOW["snow_transfer"])


def grid(folder):
    with np.load(folder / "haduk_5km_build.npz") as f:
        allowed = {
            r["square_100km"]
            for r in csv.DictReader(open(ROOT / "checks/data/haduk_split.csv"))
            if r["part"] == "build"
        }
        squares = {
            f"{int(e // 1e5)}_{int(n // 1e5)}"
            for e, n in zip(f["e"], f["n"], strict=True)
        }
        if not squares <= allowed:
            raise ValueError("expected build squares only")
        z = f["height"].astype(float)
        t, p = (f[k].astype(float).reshape(-1, len(z)) for k in ("tas", "rainfall"))
        seen = winter(f["snowLying"].astype(float)).mean(0)
    bands = np.digitize(z, [200, 400])
    exposure = w.snow_exposure(z)
    rule = w.PatchRule(VALUE["melt_open"], 240.0, 0.0, w.DAY_SPREAD, 1.0)
    for seed in range(3):
        for name, transfer in [
            ("drifts", 0.6),
            ("drifts_bursts", 0.6),
            *(("drifts_wet", x) for x in TRANSFERS),
        ]:
            weather, _ = w.snow_days_weather(
                len(t),
                seed,
                persistence=0.5 if name == "drifts_wet" else None,
                bursts=name == "drifts_bursts",
            )
            cover, liquid, store = w.snow_patches(
                t, p, transfer * exposure, exposure, weather, rule
            )
            np.testing.assert_allclose(
                (p - liquid).sum(0), store[-1], atol=1e-7, rtol=0
            )
            ratio = winter(cover.reshape(-1, 12, len(z))).mean(0) / np.maximum(
                seen, 0.1
            )
            print(
                seed,
                name,
                transfer,
                np.round([np.median(ratio[bands == i]) for i in range(3)], 4),
                flush=True,
            )


def stations(folder):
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
            exposure = w.snow_exposure(float(r["height_m"]))
            for seed in range(3):
                weather, _ = w.snow_days_weather(
                    len(t), seed, persistence=w.SNOW_WET_PERSIST
                )
                seen = 7 * np.mean(
                    [
                        weather.days[k] * np.mean(np.array(have[k]) >= 1)
                        for k in np.flatnonzero(ok)
                    ]
                )
                for transfer in TRANSFERS:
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
                    )
                    counts = cover.ravel()[ok]
                    cm = np.average(depth.ravel()[ok], weights=counts) * 100 / DENSITY
                    results.setdefault((group(r), seed, transfer), []).append(
                        [seen, 7 * counts.mean(), observed.mean(), cm]
                    )
    for label, rows in results.items():
        print(label, len(rows), np.round(np.median(rows, axis=0), 2))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    grid(folder)
    stations(folder)
    engine_basins(
        folder / "BASINS.build.npz",
        seasonal=folder / "river_flows.csv",
        transfers=TRANSFERS,
    )
