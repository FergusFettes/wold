"""Which ground can start a bog with till at its measured flow, by long and short ways to a stream, and whether the lost dated peats have any (north_bogs.yaml).

uv run python experiments/tight_till.py OUT      OUT: the folder of stores and runs"""

import sys

import numpy as np
import peat_dates
import peat_ground

from wold.history.guard import before
from wold.sources.ground import SUPERFICIAL, transmissivity

WET_M = 10.0  # of till that is full of water, assumed as in sources/ground.py
TILL = (0.006, 0.027, 0.10)  # m a day, quarters and middle: MacDonald et al. 2012, table 1


def main(out: str) -> None:
    z = np.load(f"{out}/peat-nation-68f4a91/in-sea-open-sun.npz")
    f, w = before(f"{out}/gb-68f4a91/natural"), np.load(f"{out}/burns/ways-29e2a945.npz")
    r, c = z["at"].T
    kinds = {k: np.nan_to_num(f[k][r, c]).astype(int) for k in ("bedrock_class", "superficial_class")}
    till, flow = kinds["superficial_class"] == SUPERFICIAL.index("till"), transmissivity(kinds)
    spare = (z["k_pr"].astype(float) - z["k_pet"]).sum(1) / 365.25 / 1000
    slope = z["p_slope"][:, 0]
    flat = np.degrees(np.arctan(slope)) < 3

    rec = peat_dates.records()
    near = peat_dates.around(z["at"], rec["x"], rec["y"])
    begun = {k: peat_dates.begun(np.load(f"{out}/evaporation-peat/dates-{k}.npz")) for k in ("sun", "sun-streams")}
    lost = (begun["sun-streams"] < 0) & (begun["sun"] >= 0)
    build = np.isin(np.arange(len(r)), np.load("experiments/peat_sample.npz")["square"])
    north = build & (r < 680)

    def close(v, which, how=np.any):
        return how(np.append(v, False)[near[which]], axis=1).mean()

    print(f"till: {till[build].mean():.0%} of build squares, {close(till, lost, np.mean):.0%} round the {lost.sum()} lost peats, {close(till, ~lost, np.mean):.0%} round the others")
    ways = {"long": z["p_to_channel"], "short on uplands": np.where(w["upland"][r, c] > 0, w["mapped"][r, c], w["lines"][r, c]), "short": w["mapped"][r, c]}
    for name, way in ways.items():
        fall = slope / (2 * way)
        rules = {"today's flows": flow * fall < spare} | {f"till at {k}": np.where(till, WET_M * k, flow) * fall < spare for k in TILL}
        path = f"{out}/evaporation-peat/ways-{name.replace(' ', '-')}.npz"
        np.savez(path, at=z["at"], k_pr=z["k_pr"], k_pet=z["k_pet"], p_slope=z["p_slope"], p_to_channel=way)
        rules["and the rock below"] = peat_ground.tight(path, f"{out}/ground-units/units-3.npz", np.arange(len(r)))
        for rule, t in rules.items():
            print(f"{name:16} {rule:18} tight, north {t[north].mean():.0%}, under 3 degrees {t[north & flat].mean():.0%}; near a lost peat {close(t, lost):.0%}, near the others {close(t, ~lost):.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
