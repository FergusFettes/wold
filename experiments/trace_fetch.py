"""Reads Britain's rows of CHELSA-TraCE21k, every century of the last 12,000 years, off its open server, and keeps them as they come (trace_climate.yaml).
uv run python experiments/trace_fetch.py FOLDER [READS_AT_ONCE]     one file a century; a second run goes on where the first stopped

Karger et al. 2023, doi 10.5194/cp-19-439-2023, data 10.16904/envidat.211. CC BY-SA 4.0: what is made from it carries the same licence."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.windows import Window

BASE = "https://os.zhdk.cloud.switch.ch/chelsav1/chelsa_trace"
WEST, SOUTH, EAST, NORTH, STEP = -8.5, 49.5, 2.8, 61.2, 24  # every 24th pixel of 30 seconds: 0.2 degrees
LAST = 20  # the file number of 1900 to 1990, which stands for 0 BP; one less each century back (technical documentation, table 4)
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_USERAGENT="wold", GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="5", GDAL_HTTP_TIMEOUT="90")


def rows(job):
    """One month of one variable as stored: K x 10, or mm a month. None if the server has no such file."""
    name, month, century = job
    try:
        with rasterio.Env(**ENV), rasterio.open(f"/vsicurl/{BASE}/{name}/CHELSA_TraCE21k_{name}_{month}_{LAST - century}_V1.0.tif") as f:
            (r0, c0), (r1, c1) = f.index(WEST, NORTH), f.index(EAST, SOUTH)
            at = range(r0, r1 + 1, STEP)
            v = np.stack([f.read(1, window=Window(c0, r, c1 - c0 + 1, 1))[0, ::STEP] for r in at])
            return v, np.array([f.xy(r, c0)[1] for r in at]), np.array([f.xy(r0, c)[0] for c in range(c0, c1 + 1, STEP)])
    except RasterioIOError as e:
        if "404" in str(e) or "does not exist" in str(e):
            return None
        raise


def main():
    to, many = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4
    to.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with ThreadPoolExecutor(many) as ex:
        for century in range(121):
            out = to / f"{100 * century:05d}.npz"
            if out.exists():
                continue
            jobs = [(n, m, century) for n in ("tasmin", "tasmax", "pr") for m in range(1, 13)]
            got = dict(zip(jobs, ex.map(rows, jobs), strict=True))
            some = next(v for v in got.values() if v is not None)
            part = to / f"{out.stem}.part.npz"
            np.savez_compressed(part, latitude=some[1], longitude=some[2], **{f"{n}_{m:02d}": v[0] for (n, m, _), v in got.items() if v is not None})
            part.rename(out)
            gone = [f"{n} {m}" for (n, m, _), v in got.items() if v is None]
            print(f"{100 * century} BP, {time.time() - began:.0f} s" + (f"; not on the server: {', '.join(gone)}" if gone else ""), flush=True)


if __name__ == "__main__":
    main()
