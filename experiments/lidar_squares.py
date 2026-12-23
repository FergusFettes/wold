"""Read England's lidar over the squares of ground_squares.csv and keep 10 m means and lowest points: today's map, and for the build half that of 2022 too.
Nothing raw is written. Environment Agency, Open Government Licence v3.

uv run python experiments/lidar_squares.py build|test OUT.npz"""

import csv
import io
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds

from wold.sources.rasters import GDAL_HTTP
from wold.sources.terrain import EA, _os_letters

WCS = ("https://environment.data.gov.uk/spatialdata/lidar-composite-digital-terrain-model-dtm-2m/wcs?service=WCS&version=2.0.1&request=GetCoverage"
       "&CoverageId=09ea3b37-df3a-4e8b-ac69-fb0842227b04__Lidar_Composite_Elevation_DTM_2m&format=image/tiff&subset=E({},{})&subset=N({},{})")
EACH, WHOLE, PAUSE_S = 25, 0.95, 1.0  # squares of a kind; share of a square the map must cover; between two askings
SQUARES = Path(__file__).resolve().parents[1] / "checks/data/ground_squares.csv"


def tens(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = z.reshape(100, z.shape[0] // 100, 100, -1).swapaxes(1, 2).reshape(100, 100, -1)
    gone = np.isnan(b).mean(-1) > 0.5
    b = np.where(gone[..., None], 0, b)
    return tuple(np.where(gone, np.nan, f(b, -1)).astype("float32") for f in (np.nanmean, np.nanmin))


def today(x: int, y: int) -> np.ndarray:
    ask = urllib.request.Request(WCS.format(x, x + 1000, y, y + 1000), headers={"User-Agent": "wold"})
    for turn in range(8):  # the service limits how often it is asked: one at a time, and wait as it says
        time.sleep(PAUSE_S)
        try:
            with urllib.request.urlopen(ask, timeout=60) as r, rasterio.open(io.BytesIO(r.read())) as f:
                z = f.read(1).astype("float64")
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or turn == 7:
                raise
            wait = e.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else 15 * 2**min(turn, 3))
    if z.shape != (500, 500):
        raise ValueError(f"{x} {y}: {z.shape}")
    return np.where((np.abs(z) > 5000) | (z == 0), np.nan, z)  # outside England the service answers 0


def before(x: int, y: int) -> np.ndarray:
    e, n = x // 5000 * 5000, y // 5000 * 5000
    code = f"{_os_letters(e, n)}{e % 100_000 // 10_000}{n % 100_000 // 10_000}{'n' if n % 10_000 else 's'}{'e' if e % 10_000 else 'w'}"
    try:
        with rasterio.Env(**GDAL_HTTP), rasterio.open(f"/vsicurl/{EA}/{code}_DTM_1m.tif") as f:
            z = f.read(1, window=from_bounds(x, y, x + 1000, y + 1000, f.transform), masked=True, boundless=True).astype("float64").filled(np.nan)
    except rasterio.errors.RasterioIOError:
        return np.full((500, 500), np.nan)
    z = np.where(np.abs(z) > 5000, np.nan, z)
    return z.reshape(500, 2, 500, 2).mean((1, 3))


def main(part: str, out: str) -> None:
    rows, keep, kept = [r for r in csv.DictReader(SQUARES.open()) if r["part"] == part], [], Path(out).parent / f"{part}-squares"
    kept.mkdir(parents=True, exist_ok=True)
    for kind in dict.fromkeys(r["kind"] for r in rows):
        got = asked = 0
        for r in (r for r in rows if r["kind"] == kind):
            if got == EACH:
                break
            x, y, asked = int(r["x"]), int(r["y"]), asked + 1
            one = kept / f"{x}_{y}.npz"
            if not one.exists():
                z = today(x, y)
                whole = np.isfinite(z).mean() >= WHOLE
                a = [*tens(z), *(tens(before(x, y)) if part == "build" else ())] if whole else []
                np.savez_compressed(one, *a)
            with np.load(one) as f:
                a = [f[k] for k in f.files]
            if a and np.mean(np.nan_to_num(a[0]) == 0) <= 1 - WHOLE:
                got += 1
                keep.append((kind, x, y, *a))
        print(f"{kind}: {got} squares of {asked} asked for", flush=True)
    names = ["kind", "x", "y", "mean", "low", "mean_2022", "low_2022"]
    np.savez_compressed(out, **{n: np.stack([k[i] for k in keep]) for i, n in enumerate(names[: len(keep[0])])})


if __name__ == "__main__":
    main(*sys.argv[1:3])
