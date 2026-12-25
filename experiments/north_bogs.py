"""Why bogs spread too far in the north on the better evaporation (north_bogs.yaml).

uv run python experiments/north_bogs.py loss STORE IN.npz     what open bog loses to the air in the wet west, beside a blanket bog's measured months. IN: `wold peat`'s, with both evaporations"""

import sys

import numpy as np

from wold.engine import Engine, Places
from wold.engine.params import CANOPY, COVER_TEXTURE

KERRY = np.array([21, 18, 28, 38, 49, 49, 53, 46, 34, 23, 19, 16])  # mm, January on: Sottocornola and Kiely 2010
RAIN_MM, HIGH_M, SQUARES, DEEP_M = 1800, 300, 400, 1.5


def bog(n: int, way: float) -> Places:
    one = np.ones((n, 1))
    return Places([str(i) for i in range(n)], ["lower_slope"], one, DEEP_M * one, 5 * one, 0 * one, np.full((n, 1), COVER_TEXTURE["peat"]), bog=np.ones((n, 1), bool), to_channel=np.full(n, way), slope=0.02 * one)


def loss(store: str, path: str) -> None:
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    z = np.load(path)
    r, c = z["at"].T
    high = fetch(BRITAIN, "open", store).fields["elevation"][r, c]
    s = np.random.default_rng(0).choice(np.flatnonzero((z["k_pr"].sum(1) > RAIN_MM) & (high < HIGH_M)), SQUARES, replace=False)
    print(f"{SQUARES} squares: rain {z['k_pr'][s].sum(1).mean():.0f} mm, {z['k_tas'][s].mean():.1f} C")
    print("measured in Kerry     ", KERRY.sum(), dict(zip(range(1, 13), KERRY.tolist(), strict=True)))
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


if __name__ == "__main__":
    {"loss": loss}[sys.argv[1]](*sys.argv[2:])
