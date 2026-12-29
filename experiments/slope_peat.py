"""Building. Run as steep_hollows with valleys, compare four peat histories.
uv run python experiments/slope_peat.py DATA WORKERS [COUNT]
uv run python experiments/slope_peat.py report FOLDER
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import steep_hollows as hills
import yaml
from wold.history import peat
from wold.settings import PROFILES

pan = hills.pan


def one(args):
    job, double, bound = args
    history, last = [], []
    grow, year = peat.bogs, pan.Sloping.year

    def record(self, *a, **kw):
        f = year(self, *a, **kw)
        if self.century == peat.START // peat.EVERY - 1:
            d = f["water_depth"][0, :, 0]
            last.append([d[:, [11, 0, 1]].mean(1), d[:, 5:8].mean(1), f["wetness"][0, :, 0]])
        return f

    def run(*a, **kw):
        bog, loss = grow(*a, **kw, double_slope=double, bound_peat=bound)
        assert loss < 1e-7, loss
        history.append(bog[:, 0])
        return bog, loss

    with patch.object(peat, "bogs", run), patch.object(pan.Sloping, "year", record):
        depth = pan.one(job)[-1]
    assert len(last) == peat.YEARS
    collapse = (history[0].max(0) >= peat.BOG_M) & (depth < 0.01)
    values = np.vstack([np.mean(last, axis=0), depth, depth >= peat.BOG_M, collapse])
    assert np.isfinite(values).all()
    return values


def main(data, workers, count):
    path, s, free, clay, parts = hills.prepare(data, workers, count, True)
    both = PROFILES["integration"].double_slope
    assert both and not PROFILES["release"].double_slope
    arms = [(False, False), (both, False), (False, True), (both, True)]
    for terrain, (way, drain, slope) in enumerate(parts.transpose(1, 2, 0, 3)):
        tight = pan.peat_ground.tight("weather.npz", "units.npz", np.arange(len(s)), slope=slope)
        valid = np.isfinite(way)
        jobs, indices = [], []
        for soil in ("tight", "free"):
            r, c = np.nonzero((tight == (soil == "tight")) & valid)
            for i, j in zip(*[np.array_split(a, 1 + len(a) // 500) for a in (r, c)], strict=True):
                if len(i):
                    indices.append((i, j))
                    jobs.append((path, s[i], way[i, j], drain[i, j] * way[i, j], clay[i], soil, "sun", "working"))
        if terrain == 0:
            with ProcessPoolExecutor(1) as warm:
                warm.submit(one, ((*jobs[0], 0), False, False)).result()
        cases = [(seed, *arm) for seed in range(3) for arm in (arms if terrain else arms[:1])]
        tasks = [((*job, seed), double, bound) for seed, double, bound in cases for job in jobs]
        with ProcessPoolExecutor(workers) as pool:
            results = pool.map(one, tasks)
            for seed, double, bound in cases:
                out = np.zeros((6, *way.shape))
                for i, j in indices:
                    out[:, i, j] = next(results)
                name = f"panel-{terrain}-{seed}-{int(double)}{int(bound)}"
                print(name, "cover %", 100 * (free * out[4].mean(1)).mean(), "collapses", out[5].sum(), flush=True)
                np.savez_compressed(name, out=out, slope=slope, valid=valid, free=free)


def report(folder):
    """Paired contrasts in valid fifths by terrain slope. Cover here is within each band."""
    rows = {}
    for seed in range(3):
        for arm in ("00", "10", "01", "11"):
            with np.load(folder / f"panel-1-{seed}-{arm}.npz") as z:
                slope, valid, out = z["slope"], z["valid"], z["out"]
                if arm == "00":
                    base = out
                for label, band in (("under 5%", slope < .05), ("5 to under 20%", (slope >= .05) & (slope < .2)), ("20% and up", slope >= .2)):
                    keep = valid & band
                    values = (out if arm == "00" else out-base)[:, keep]
                    row = np.r_[values[:5].mean(1)*[1000, 1000, 100, 1000, 100], values[5].sum()]
                    rows.setdefault(f"{label} ({keep.sum()})", {}).setdefault(arm, []).append(row.round(3).tolist())
    print(yaml.safe_dump(rows, sort_keys=False, default_flow_style=None))


if __name__ == "__main__" and sys.argv[1] == "report":
    report(Path(sys.argv[2]))
elif __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
