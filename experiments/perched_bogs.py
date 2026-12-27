"""Hill soil over a layer under the better evaporation, on made-up squares (perched_bogs.yaml).

uv run python experiments/perched_bogs.py water     winter water over the layer, by rain and slope; seconds
uv run python experiments/perched_bogs.py grow      peat over the full span at one climate, three seeds"""

import sys
import time

import numpy as np

from wold.engine import Engine, Places
from wold.engine.core import STEPS
from wold.engine.held import PERCH_DEPTH_M, PERCH_LEAKS, perch_shares
from wold.history import peat
from wold.history.nation import month
from wold.settings import PROFILES

MONTH = np.arange(12)
WINTER = [11, 0, 1, 2]
RAIN = (900.0, 1400.0, 1900.0, 2400.0)  # mm a year
SLOPES = (1.0, 3.0, 6.0, 11.0, 20.0)  # degrees
PET = (620.0, 510.0)  # mm a year asked on hills, by warmth and by the sun: an assumed pair, 110 apart, within the 80 to 140 less by the sun on hills (experiments/height_evaporation.yaml); the pair itself is in no experiment (sun_wind_evaporation.yaml has 586 and 499 over 1,500 mm of rain)
WAY_M, SOIL_M, WET_M, YEARS = 140.0, 0.6, 0.4, 6


def year(rain: float, pet: float) -> dict:
    """One average year, (12,): a hill's warmth, rain heaviest in winter, evaporation in summer."""
    wet = 1 + 0.4 * np.cos((MONTH - 0.5) / 6 * np.pi)
    asked = np.maximum(1 - np.cos((MONTH - 0.5) / 6 * np.pi), 0.05)
    return {"tas": 7 - 5 * np.cos((MONTH - 0.5) / 6 * np.pi), "pr": rain * wet / wet.sum(), "pet": pet * asked / asked.sum()}


def hill(n: int, tan: float, **kw) -> Places:
    one = np.ones((n, 1))
    return Places([str(i) for i in range(n)], ["lower_slope"], one, SOIL_M * one, 20 * one, 0 * one, np.full((n, 1), "sandy_loam"), slope=np.full((n, 1), tan), to_channel=np.full(n, WAY_M), **kw)


def kinds(tan: float, n: int) -> dict[str, Places]:
    """Free rock, the layer's parts, and tight rock for a bound; `n` places of each."""
    out = {"free": hill(n, tan), "tight": hill(n, tan, tight=np.ones((n, 1), bool))}
    for leak in PERCH_LEAKS:
        out[f"leak {leak:g}"] = hill(n, tan, perch=np.full((n, 1), PERCH_DEPTH_M), perch_leak=np.full((n, 1), leak))
    return out


def both(rains) -> dict:
    """The average years at `rains`, (warmth and sun, places, months)."""
    return {k: np.array([[year(r, p)[k] for r in rains] for p in PET]) for k in ("tas", "pr", "pet")}


def water() -> None:
    ask = both(RAIN)
    for deg in SLOPES:
        tan = float(np.tan(np.radians(deg)))
        shares = perch_shares(tan, PROFILES["integration"].perched)
        wet = {}
        for name, p in kinds(tan, len(RAIN)).items():
            e = Engine(p, ["simple"] * 2, ["simple"] * 2, ["off"] * 2, cover="grass", steps=STEPS | {"simple": 20})
            for _ in range(YEARS):
                got = e.year(ask)
            assert np.abs(e.residual()).max() < 1e-6
            wet[name] = got["water_depth"][:, :, 0][:, :, WINTER].mean(-1) <= WET_M  # (warmth and sun, rain)
            if deg == 3 and name in ("free", "leak 0.2"):
                print(f"the check first, 3 degrees by the sun at 1,900 mm: {name} stands {got['water_depth'][1, 2, 0][WINTER].mean():.2f} m down in winter")
        for run, k in enumerate(("warmth", "sun")):
            held = (1 - shares.sum()) * wet["free"][run] + sum(s * wet[f"leak {leak:g}"][run] for s, leak in zip(shares, PERCH_LEAKS, strict=True))
            spare = [f"{(r - PET[run]) / 365.25:.1f}" for r in RAIN]
            print(f"{deg:4.0f} degrees, by {k}: spare rain {spare} mm a day; share held wet {np.round(held, 2).tolist()}; free wet {wet['free'][run].tolist()}, tight wet {wet['tight'][run].tolist()}")


def grow() -> None:
    t, rain = time.time(), 1900.0
    now = {"tas": year(rain, 0)["tas"][None], "pr": year(rain, 0)["pr"][None], "pet": np.array([[year(rain, p)["pet"]] for p in PET])}
    for deg in (3.0, 6.0, 11.0):
        tan = float(np.tan(np.radians(deg)))
        shares = perch_shares(tan, PROFILES["integration"].perched)
        depth = {}
        for name, p in kinds(tan, 1).items():
            rows = []
            for seed in range(3):
                bog, lost = peat.bogs(p, lambda age: now, 2, seed=seed, washes=peat.WASHED, **month(20))
                assert lost < 1e-6, (name, seed, lost)
                rows.append(bog[-1, :, 0])
            depth[name] = np.array(rows)  # (seeds, warmth and sun)
        left = 1 - shares.sum()
        for run, k in enumerate(("warmth", "sun")):
            layer = left * depth["free"][:, run] + sum(s * depth[f"leak {leak:g}"][:, run] for s, leak in zip(shares, PERCH_LEAKS, strict=True))
            boggy = left * (depth["free"][:, run] >= peat.BOG_M) + sum(s * (depth[f"leak {leak:g}"][:, run] >= peat.BOG_M) for s, leak in zip(shares, PERCH_LEAKS, strict=True))
            line = ", ".join(f"{name} {d[:, run].mean():.2f} m" for name, d in depth.items())
            print(f"{deg:.0f} degrees, by {k}: peat today {line}; the layer's ground weighted {layer.mean():.2f} m, bog on {boggy.mean():.2f} of it; paired by seed, layer less free {np.round(layer - depth['free'][:, run], 2).tolist()} m, bog share less free's {np.round(boggy - (depth['free'][:, run] >= peat.BOG_M), 2).tolist()}")
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    {"water": water, "grow": grow}[sys.argv[1]]()
