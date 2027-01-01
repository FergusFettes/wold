"""The gate for floodplains of which a share, not known which, has gravel below that carries a mound (plain_sourced.yaml, issue #4).

uv run python experiments/plain_sourced.py arm STORE KINDS.npy LANDIS_FOLDER RIVERS.npz shut|60|300|1500     # one floor under every plain; writes out/plain/; run side by side
uv run python experiments/plain_sourced.py mix STORE KINDS.npy LANDIS_FOLDER                                 # the shares put together"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import plain_gate
from pits_gley import ahead
from plain_river import Arm, Rivers, built, forced, heads, opens

OUT = Path(__file__).parent.parent / "out" / "plain"
SHARES, GRAVELS, SILT_M = (0.65, 0.5, 0.75), (300, 60, 1500), 2.0  # the first of each is the arm; the others are its range
plain_gate.MOST = 2000


def arm(store, kinds, landis, lines, floor):
    on, net = plain_gate.ground(store, kinds, landis), Rivers(store, lines)
    p, h = on.places, on.places.habitats.index("floodplain")
    a = Arm() if floor == "shut" else Arm(gravel="all", mound=float(floor), served=True)
    if floor != "shut":
        deep = p.soil_depth.copy()
        print("soil of plains in the store, m, quarters", np.quantile(deep[:, h], [0.25, 0.5, 0.75]))
        deep[:, h] = SILT_M
        p = replace(p, soil_depth=deep)
    mean_year = {k: np.asarray(on.fields[k], float)[None] for k in ("tas", "pr", "pet")}
    d, river = heads(a, net, *on.at.T, p, on.fields, [mean_year] * plain_gate.YEARS, "simple")
    e, year = built(a, p, opens(on.fields), river, "simple"), forced(a, mean_year, d[-1])
    for _ in range(plain_gate.YEARS):
        out = e.year(year)["water_depth"][0, :, h]
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError("the books do not balance")
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"{floor}.npy", out)
    plain_gate.show(on, floor, out)


def mixed_rank(gravel, shut, gleyed, share):
    """Chance the gleyed pit is wetter, drawing each pit's floor independently."""
    gleyed = np.asarray(gleyed, dtype=bool)
    if not np.isfinite(gravel).all() or not np.isfinite(shut).all():
        raise ValueError("need finite pit depths on both floors")
    floors = ((share, gravel), (1 - share, shut))
    return sum(
        p * q * ahead(-np.where(gleyed, left, right), gleyed)
        for p, left in floors
        for q, right in floors
        if p * q
    )


def mix(store, kinds, landis):
    """Every plain counts twice: `share` of its area with the open floor and the rest with the shut one. It is wet by the area that is wet."""
    on = plain_gate.ground(store, kinds, landis)
    winter = {k: np.load(OUT / f"{k}.npy")[:, plain_gate.WINTER].mean(1) for k in ("shut", *map(str, GRAVELS))}
    if any(not np.isfinite(v).all() for v in winter.values()):
        raise ValueError("need finite winter depths on every floor")
    wet = {k: (v < plain_gate.WET_M) * 1.0 for k, v in winter.items()}
    real = on.km2 > 0
    patch = np.unique(on.at[:, 0] // 20 * 1000 + on.at[:, 1] // 20, return_inverse=True)[1]
    drawn = np.random.default_rng(0).multinomial(patch.max() + 1, np.full(patch.max() + 1, 1 / (patch.max() + 1)), 1000)[:, patch] * on.km2
    ends = on.rain < plain_gate.DRY, on.rain >= plain_gate.RAINY
    bands = [(on.rain >= a) & (on.rain < b) for a, b in plain_gate.BANDS]
    part = lambda x, q: np.average(x[q & real], weights=on.km2[q & real])  # noqa: E731
    again = lambda x, q: drawn[:, q] @ x[q] / drawn[:, q].sum(1)  # noqa: E731
    print("share with gravel, m2 a day | wet under 650 mm, over 800, apart (nine in ten) | driest band (nine in ten) | by band | a gleyed pit stands wetter")
    for g in GRAVELS:
        for s in SHARES:
            x = s * wet[str(g)] + (1 - s) * wet["shut"]
            dry, rainy, all_ = part(x, ends[0]), part(x, ends[1]), [part(x, b) for b in bands]
            gap, low = np.quantile(again(x, ends[1]) - again(x, ends[0]), [0.05, 0.95]), np.quantile(np.min([again(x, b) for b in bands], 0), [0.05, 0.95])
            met = abs(dry - rainy) <= plain_gate.APART, min(all_) >= plain_gate.LEAST
            rank = mixed_rank(winter[str(g)][on.pit], winter["shut"][on.pit], on.gleyed, s)
            print(f"{s:.2f} {g:5d} | {dry:.0%} {rainy:.0%} {100 * (rainy - dry):+.0f} ({100 * gap[0]:+.0f} to {100 * gap[1]:+.0f}) {'met' if met[0] else 'NOT MET'} | {min(all_):.0%} ({low[0]:.0%} to {low[1]:.0%}) {'met' if met[1] else 'NOT MET'} | {' '.join(f'{100 * v:.0f}' for v in all_)} | {rank:.2f}")


if __name__ == "__main__":
    {"arm": arm, "mix": mix}[sys.argv[1]](*sys.argv[2:])
