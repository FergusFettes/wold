"""Paired warming of three climates. See warmer.yaml.

uv run --with-editable WEALD python experiments/warmer.py
"""

from pathlib import Path

import numpy as np
import yaml
from weald.processes import rates, water

from wold import Engine, Warmed, rivers
from wold.sources.climate import day_length, steam, thornthwaite

PLACES = ("dry", "middle", "hill")
FORMS = ("thornthwaite", "relative", "vapour_pressure")
DEGREES = (0, 1, 2, 4)


def monthly(series, years):
    path = Path(__file__).parents[1] / "checks/data" / f"{series}_monthly.txt"
    rows = [line.split() for line in path.read_text(encoding="latin1").splitlines()]
    months = {int(r[0]): r[1:13] for r in rows if r and r[0].isdigit() and 1961 <= int(r[0]) <= 2025}
    return np.array([months[y] for y in years.flat], float).reshape(*years.shape, 12)


def panel():
    # Four five-year blocks per seed, retaining the year before each for spin-up.
    starts = np.stack([np.random.default_rng(s).integers(1962, 2022, 4) for s in range(3)])
    years = (starts[..., None] + np.arange(5)).reshape(3, -1)
    years = np.stack([years - 1, years], -1)
    shape = (3, 20, len(PLACES))

    def cells(values):
        return np.broadcast_to(values, shape).ravel()

    def months(series):
        return np.repeat(monthly(series, years).reshape(-1, 2, 12), len(PLACES), axis=0)

    lat = cells([52, 53, 56])
    tas = months("hadcet") + cells([1, 0, -4])[:, None, None]
    pr = months("hadewp") * cells([0.65, 1, 1.8])[:, None, None]
    assert np.all(pr >= 0) and np.all(tas > -90)
    return dict(tas=tas, pr=pr, lat=lat[:, None], elevation=cells([50, 100, 550])[:, None],
                sun=day_length(lat)[:, None] * cells([0.4, 0.34, 0.25])[:, None, None],
                dtr=cells([9, 8, 6])[:, None, None], damp=steam(tas) * cells([0.75, 0.8, 0.85])[:, None, None],
                wind=cells([3, 4, 6])[:, None, None])


def score(v, form, degrees):
    if form == "thornthwaite":
        tas = v["tas"] + degrees
        pet = thornthwaite(tas, v["lat"])
    else:
        w = Warmed(lambda *_: v, degrees, form)(0, None, None)
        tas, pet = w["tas"], w["pet"]
    pr = v["pr"]
    engine = Engine(rivers.map_soil(len(tas)), ["fine"], ["off"], ["off"], cover="grass")
    for y in range(2):
        before = engine.books.copy()
        out = engine.year({k: a[None, :, y] for k, a in dict(tas=tas, pr=pr, pet=pet).items()}, keep=True)
    np.testing.assert_allclose(engine.residual(), 0, atol=1e-7)
    m = out["months"]
    summer = (m["soil"] + m["subsoil"])[0, :, 0, 5:8].mean(-1)
    aet = (engine.books - before)[0, :, 1:3].sum(-1)
    shortage = 1 - water.forclim_bucket(pr, pet, tas, 170.0)
    slopes = "thornthwaite" if form == "thornthwaite" else "sun"
    pine = rates.drought_line_b(["pine"], "hard", slopes)[0]
    values = np.stack([pet[:, 1].sum(-1), aet, summer, 100 * shortage, 100 * np.minimum(1, pine * shortage)], -1)
    assert np.isfinite(values).all()
    return values.reshape(3, 20, len(PLACES), -1).mean(1)


if __name__ == "__main__":
    fitted = yaml.safe_load(Path(__file__).with_name("drought_line_ends_sun.yaml").read_text())
    for end in ("kind", "hard"):
        names = ["oak", "beech", "pine"]
        np.testing.assert_array_equal(rates.drought_line_b(names, end, "sun"),
                                      [fitted["slopes"][name][end] for name in names])
    v = panel()
    for form in FORMS:
        control = score(v, form, 0)
        for degrees in DEGREES:
            change = score(v, form, degrees) - control if degrees else control
            for name, seeds in zip(PLACES, change.transpose(1, 0, 2), strict=True):
                print(form, degrees, name, *(f"{a:.2f} [{b:.2f},{c:.2f}]" for a, b, c in
                                           zip(seeds.mean(0), seeds.min(0), seeds.max(0), strict=True)))
