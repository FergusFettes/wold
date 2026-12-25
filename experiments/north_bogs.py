"""Why bogs spread too far in the north on the better evaporation (north_bogs.yaml).

uv run python experiments/north_bogs.py loss STORE IN.npz     what open bog loses to the air in the wet west, beside a blanket bog's measured months. IN: `wold peat`'s, with both evaporations
uv run python experiments/north_bogs.py streams STORE IN.npz WAYS.npz OUT.npz     IN with the way to mapped streams (burns.py) on the squares WAYS has, and tight ground by it
uv run python experiments/north_bogs.py told STORE IN.npz NAME=GROWN.npz ...     bog, % of open ground, north and south; reads no map of peat"""

import sys

import numpy as np

from wold.engine import Engine, Places
from wold.engine.params import CANOPY, COVER_TEXTURE

EQUAL = {5: (0.71, 0.76), 8: (0.82, 0.85)}  # Stormossen, Sweden: what the open bog lost over equilibrium evaporation, May and August of two years; 0.8 on the mean (Kellner 2001, p. 116)
NORTH = 1230 - 550  # rows of the map over 550 km north, as in finer_peat.py
FLAT = 3  # degrees
RAIN_MM, HIGH_M, SQUARES, DEEP_M = 1800, 300, 400, 1.5


def bog(n: int, way: float) -> Places:
    one = np.ones((n, 1))
    return Places([str(i) for i in range(n)], ["lower_slope"], one, DEEP_M * one, 5 * one, 0 * one, np.full((n, 1), COVER_TEXTURE["peat"]), bog=np.ones((n, 1), bool), to_channel=np.full(n, way), slope=0.02 * one)


def equilibrium(store: str) -> np.ndarray:
    """Evaporation of a wide wet surface that has made its own air damp, mm a month, (1230, 660, 12): `sunny` with no wind."""
    from unittest.mock import patch

    from wold.grid import Grid
    from wold.history.guard import BRITAIN
    from wold.sources import Raw, climate
    from wold.store import fetch

    whole = climate.penman_monteith
    with patch.object(climate, "penman_monteith", lambda tas, dtr, sun, damp, wind, lat, up: whole(tas, dtr, sun, damp, 0 * wind, lat, up)):
        high = fetch(BRITAIN, "open", store).fields["elevation"].astype(float)
        return climate.sunny(Raw.default(), Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(high), carry=high)


def loss(store: str, path: str) -> None:
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    z = np.load(path)
    r, c = z["at"].T
    high = fetch(BRITAIN, "open", store).fields["elevation"][r, c]
    s = np.random.default_rng(0).choice(np.flatnonzero((z["k_pr"].sum(1) > RAIN_MM) & (high < HIGH_M)), SQUARES, replace=False)
    print(f"{SQUARES} squares: rain {z['k_pr'][s].sum(1).mean():.0f} mm, {z['k_tas'][s].mean():.1f} C")
    even = equilibrium(store)[r[s], c[s]]
    print(f"equilibrium evaporation, May to September {even[:, 4:9].sum(1).mean():.0f} mm")
    for name, k in (("sun", "k_sun"), ("warmth", "k_pet")):
        w = {"tas": z["k_tas"][s].astype(float)[None], "pr": z["k_pr"][s].astype(float)[None], "pet": z[k][s].astype(float)[None]}
        for way in (100.0, 300.0):
            e, got, rng = Engine(bog(SQUARES, way), ["detailed"], ["simple"], ["off"], cover="grass"), [], np.random.default_rng(1)
            e._open = np.full_like(e._open, CANOPY["grass"][1])  # as history.peat.bogs has it
            for year in range(15):
                wet = np.exp(rng.normal(0, 0.3, 12) - 0.045)
                for m in range(12):
                    was = e.books.copy()
                    e.month(w["tas"][..., m], w["pr"][..., m] * wet[m], w["pet"][..., m])
                    if year >= 5:
                        got.append((e.books - was)[0, :, 1:3].sum(-1))
            by = np.array(got).reshape(10, 12, SQUARES).mean(0)
            q = np.quantile(by.sum(0), (0.1, 0.9)).round()
            print(f"by {name}, {way:.0f} m: asked {w['pet'].sum(-1).mean():.0f}, lost {by.sum(0).mean():.0f} ({q[0]:.0f} to {q[1]:.0f})", dict(zip(range(1, 13), by.mean(1).round().astype(int).tolist(), strict=True)), f"residual {np.abs(e.residual()).max():.1e}")
            print(f"   of equilibrium, May to September {by[4:9].sum() / even[:, 4:9].sum():.2f}, by month", (by[4:9].sum(1) / even[:, 4:9].sum(0)).round(2).tolist(), f"; of what the air asks {by[4:9].sum() / w['pet'][0][:, 4:9].sum():.2f}")


def streams(store: str, path: str, ways: str, out: str) -> None:
    from wold.grid import YEAR_DAYS
    from wold.history.guard import before
    from wold.sources.ground import transmissivity

    z, w, f = dict(np.load(path)), np.load(ways), before(store)
    s = w["square"]
    r, c = z["at"][s].T
    assert np.array_equal(z["at"][s], w["at"])
    carries = transmissivity({k: np.nan_to_num(f[k][r, c]).astype(int) for k in ("bedrock_class", "superficial_class")}) * z["p_slope"][s, 0] / 2
    spare = (z["k_pr"][s].astype(float) - z["k_pet"][s]).sum(1) / YEAR_DAYS / 1000
    was, had = z["p_to_channel"][s], z["p_tight"][s, 0]
    assert np.mean((carries / was < spare) != had) < 1e-3
    way, north = w["mapped"].astype(float), r < NORTH
    tight = carries / way < spare
    for name, on in (("north", north), ("south", ~north)):
        print(f"{name}: way {np.median(was[on]):.0f} to {np.median(way[on]):.0f} m in the middle; tight {had[on].mean():.0%} to {tight[on].mean():.0%}")
    z["p_to_channel"], z["p_tight"] = z["p_to_channel"].copy(), z["p_tight"].copy()
    z["p_to_channel"][s], z["p_tight"][s, 0] = way, tight
    np.savez_compressed(out, **z)


def told(store: str, inputs: str, *arms: str) -> None:
    import peat_sample

    from wold.history.guard import BRITAIN
    from wold.history.peat import BOG_M
    from wold.store import fetch

    r, c = np.load(peat_sample.PICKED)["at"].T
    free = np.nan_to_num(fetch(BRITAIN, "open", store).fields["site_fraction[class]"][r, c])[:, 3:].sum(1)
    for arm in arms:
        name, path = arm.split("=")
        b = np.load(path)["bog"]
        b = (b / 100 if b.dtype.kind == "u" else b).reshape(len(b), len(r), -1)
        flat = np.load(inputs)["p_slope"][np.load(peat_sample.PICKED)["square"], 0] < np.tan(np.radians(FLAT))
        share = {age: (b[-1 - age // 100] >= BOG_M).mean(-1) * free for age in (9000, 6000, 0)}
        print(f"{name}: bog % of ground, north and south, " + "; ".join(f"{age} BP {100 * v[r < NORTH].mean():.1f}, {100 * v[r >= NORTH].mean():.1f}" for age, v in share.items()) + f"; north today, under {FLAT} degrees {100 * share[0][flat & (r < NORTH)].mean():.1f}, steeper {100 * share[0][~flat & (r < NORTH)].mean():.1f}")


if __name__ == "__main__":
    {"loss": loss, "streams": streams, "told": told}[sys.argv[1]](*sys.argv[2:])
