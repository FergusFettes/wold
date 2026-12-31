"""What moves when wold has one evaporation, by the sun: counts over the national store (experiments/one_evaporation.yaml).

uv run python experiments/one_evaporation.py moves STORE IN.npz      IN: what `wold peat prepare` and `sea` wrote
uv run python experiments/one_evaporation.py covers STORE IN.npz     what grass, a closed wood and bare ground lose, by rain
uv run python experiments/one_evaporation.py places STORE IN.npz     grass and a closed wood at places with a measured loss"""

import sys

import numpy as np

from wold import fetch, habitat
from wold.engine import Engine
from wold.engine.core import FLUXES
from wold.engine.site import hill_peat, read_cells
from wold.grid import YEAR_DAYS
from wold.history.guard import BRITAIN
from wold.sources.ground import SUPERFICIAL, transmissivity


def moves(store: str, path: str) -> None:
    z, f = np.load(path), fetch(BRITAIN, "open", store).fields
    r, c = z["at"].T
    pr, by = z["k_pr"].astype(float), {"warmth": z["k_pet"].astype(float), "sun": z["k_sun"].astype(float)}
    year, a, b = pr.sum(1), by["warmth"].sum(1), by["sun"].sum(1)
    print(f"{len(r):,} squares; asked by the sun less by warmth, mm a year: {np.percentile(b - a, [10, 50, 90]).round()}; same to the bit (no grid of sun or wind) {np.mean((by['sun'] == by['warmth']).all(1)):.1%}")
    kinds = {k: np.nan_to_num(f[k][r, c]).astype(int) for k in ("bedrock_class", "superficial_class")}
    peat = kinds["superficial_class"] == SUPERFICIAL.index("peat")
    bog = {k: peat & (year > v.sum(1)) for k, v in by.items()}
    print(f"mapped peat {peat.sum():,}; bog {[int(v.sum()) for v in bog.values()]}; fen turned bog {int((bog['sun'] & ~bog['warmth']).sum())}, bog turned fen {int((bog['warmth'] & ~bog['sun']).sum())}")
    slope = f["slope"][r, c].astype(float)
    print("hill peat by `peat_rule='hill'`, share of all land:", [round(float(np.mean(hill_peat(year - v.sum(1), slope))), 4) for v in by.values()])
    carry = transmissivity(kinds) * z["p_slope"][:, 0] / (2 * z["p_to_channel"])
    tight = {k: carry < (year - v.sum(1)) / YEAR_DAYS / 1000 for k, v in by.items()}
    print(f"tight ground under grown peat: {[round(float(v.mean()), 4) for v in tight.values()]}; the file's own {z['p_tight'].mean():.4f}, the same as by warmth on {np.mean(z['p_tight'][:, 0] == tight['warmth']):.2%} of squares, by the sun on {np.mean(z['p_tight'][:, 0] == tight['sun']):.2%}")
    q = {k: habitat.runoff(pr, v) for k, v in by.items()}
    more = q["sun"] / q["warmth"]
    print(f"yearly runoff in the store's streams, sun over warmth: {np.percentile(more, [5, 25, 50, 75, 95]).round(3)}; width goes as its root {np.percentile(np.sqrt(more), [5, 50, 95]).round(3)}")
    for name, on in (("rain under 700 mm", year < 700), ("700 to 1,500", (year >= 700) & (year < 1500)), ("over 1,500", year >= 1500)):
        print(f"  {name}: {on.sum():,} squares, asked {np.median((b - a)[on]):+.0f} mm, runoff {np.median(more[on]):.3f}")


def lost(places, tas, pr, pet, cover: str, canopy: str = "off", crowns: float | None = None, years: int = 8) -> dict:
    """Caught, drawn and all, mm a year over each place's land, in the last of `years` usual years, by the soil trees have."""
    e = Engine(places, ["simple"], ["simple"], [canopy], cover=cover, bog=False)
    if crowns is not None:
        e.seen[:] = crowns
    for y in range(years):
        if y == years - 1:
            was = e.books[0].copy()
        e.year({"tas": tas[None], "pr": pr[None], "pet": pet[None]})
    f = dict(zip(FLUXES, (e.books[0] - was).T, strict=True))
    return {"caught": f["intercepted"], "drawn": f["evaporated"], "sent": f["stream"]}


def covers(store: str, path: str, n: str = "1500") -> None:
    z, share = np.load(path), np.nan_to_num(fetch(BRITAIN, "open", store).fields["site_fraction[class]"])
    ok = np.flatnonzero(np.isfinite(z["k_sun"]).all(1) & (share[z["at"][:, 0], z["at"][:, 1], 1:].sum(1) > 0.9))
    s = np.sort(np.random.default_rng(7).choice(ok, int(n), replace=False))
    places, _ = read_cells(store, BRITAIN, *z["at"][s].T)
    tas, pr = z["k_tas"][s].astype(float), z["k_pr"][s].astype(float)
    year = pr.sum(1)
    for by, k in (("warmth", "k_pet"), ("sun", "k_sun")):
        pet = z[k][s].astype(float)
        for name, how in (("grass", {"cover": "grass"}), ("bare", {"cover": "bare"}), ("closed wood", {"cover": "forest"}), ("weald's ground, no crowns told", {"cover": "forest", "canopy": "on"}), ("weald's ground, crowns 0.9", {"cover": "forest", "canopy": "on", "crowns": 0.9})):
            f = lost(places, tas, pr, pet, **how)
            print(f"{by:6} {name:31}", " | ".join(f"{a}-{b}: asked {pet.sum(1)[m].mean():.0f}, caught {f['caught'][m].mean():.0f}, drawn {f['drawn'][m].mean():.0f}, all {(f['caught'] + f['drawn'])[m].mean():.0f}, sent {f['sent'][m].mean():.0f}"
                                                  for a, b in ((0, 800), (800, 1500), (1500, 9999)) for m in [(year >= a) & (year < b)]))


MEASURED = {"Clipstone, sand": (643, range(457, 461), range(361, 365)), "Black Wood, chalk": (None, range(452, 456), range(141, 145)),
            "Kirkton, Balquhidder": (2354, range(251, 254), range(721, 725)), "Monachyle, Balquhidder": (2770, range(246, 249), range(721, 725))}  # fmt: skip  # rain printed, and squares about it, km east and north


def places(store: str, path: str) -> None:
    """Each cover at the open places with a measured loss, by the sun, the rain brought to what was measured there."""
    z = np.load(path)
    row, col = z["at"].T
    for name, (rain, east, north) in MEASURED.items():
        s = np.flatnonzero(np.isin(col, list(east)) & np.isin(1229 - row, list(north)) & np.isfinite(z["k_sun"]).all(1))
        p, _ = read_cells(store, BRITAIN, *z["at"][s].T)
        tas, pr, pet = (z[k][s].astype(float) for k in ("k_tas", "k_pr", "k_sun"))
        own = pr.sum(1).mean()
        pr = pr * (rain or own) / own
        say = []
        for what, how in (("grass", {"cover": "grass"}), ("closed wood", {"cover": "forest"})):
            f = lost(p, tas, pr, pet, **how)
            say.append(f"{what}: caught {f['caught'].mean():.0f}, all {(f['caught'] + f['drawn']).mean():.0f}")
        print(f"{name:24} {len(s)} squares, rain {own:.0f} in wold, {pr.sum(1).mean():.0f} given; asked {pet.sum(1).mean():.0f};", "; ".join(say))


if __name__ == "__main__":
    {"moves": moves, "covers": covers, "places": places}[sys.argv[1]](*sys.argv[2:])
