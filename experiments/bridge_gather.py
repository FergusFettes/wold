"""The land cells about Britain of HadCM3's own mean months, three sets of runs of 0 to 12,000 BP, in one small file (raw_air.yaml).

uv run python experiments/bridge_gather.py FOLDER     FOLDER holds the files as BRIDGE names them, RUNa.pdclMMM.nc from https://www.paleo.bristol.ac.uk/ummodel/data/RUN/climate/; writes britain.npz there

Singarayer and Valdes 2010, doi 10.1016/j.quascirev.2009.10.011; Davies-Barnard et al. 2017. No licence is stated: for use on this machine only, nothing made from it leaves it."""

import sys
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from wold.history.climate import BRIDGE_SETS, KYR

RUNS = dict(zip(BRIDGE_SETS, ([f"tcm{k}3" for k in "fa oy ox ow ov ou ot os or oq op oo on".split()], [f"tdxo{k}" for k in "abcdefghijklm"], [f"tdwz{k}" for k in "abcdefghijklm"]), strict=True))
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
LAT, LON = (47.5, 62.5), (-11.25, -7.5, -3.75, 0.0, 3.75)
WHAT = {"temperature": "temp_mm_1_5m", "precipitation": "precip_mm_srf", "relative_humidity": "rh_mm_1_5m", "cloudiness": "totCloud_mm_ua"}
DAYS = 30  # of every month in this model

folder, got, land = Path(sys.argv[1]), {}, None
for name, runs in RUNS.items():
    v = {n: np.zeros((len(KYR), 12, 7, len(LON))) for n in WHAT}
    for k, run in enumerate(runs):
        for m, month in enumerate(MONTHS):
            with netcdf_file(folder / f"{run}a.pdcl{month}.nc", mmap=False) as f:
                la, lo = f.variables["latitude"][:], f.variables["longitude"][:]
                i, j = np.flatnonzero((la >= LAT[0]) & (la <= LAT[1])), [int(np.flatnonzero(np.isclose(lo, q % 360))[0]) for q in LON]
                if land is None:
                    land = np.abs(f.variables["sm_mm_soil"][0, 0][i][:, j]) < 1e10  # soil only where there is land, in the first run read: 0 BP
                for n, q in WHAT.items():
                    v[n][k, m] = f.variables[q][:].reshape(-1, len(la), len(lo))[0][i][:, j]
    v["temperature"] -= 273.15
    v["precipitation"] *= 86400 * DAYS
    v["cloudiness"] *= 100
    got |= {f"{name}/{n}": a[:, :, land] for n, a in v.items()}
ga, go = np.meshgrid(la[i], LON, indexing="ij")
np.savez_compressed(folder / "britain.npz", latitude=ga[land], longitude=go[land], **got)
print(f"{land.sum()} cells of land, {len(got)} tables of {next(iter(got.values())).shape}")
