"""Where the quick outlet opens, taken from the map: yield times the height of low ground over the stream (experiments/hold_from_ground.yaml).

uv run python experiments/hold_from_ground.py paper STORE BASINS.npz     # what two readings of the map give, by ground, and how wet plains would stand. Nothing is scored
uv run python experiments/hold_from_ground.py set STORE BASINS.npz NRFA_FOLDER     # slow and quick, on slice 8's setting half
"""

import itertools
import json
import sys
import warnings
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import two_outlets as two

from wold.engine.params import TEXTURES

LOW = ("floodplain", "valley_floor", "lower_slope", "mid_slope", "upper_slope", "steep")  # not the bank: its top stands over the channel it holds


def ground(store, path):
    """The squares of two_outlets.water in the build basins: places, fields, rows and columns."""
    from daily_flows import places
    from wold.history.guard import BRITAIN

    from wold.engine.site import read_cells
    from wold.store import fetch

    d, use = np.load(path), np.load(two.WATER)["use"]
    f = fetch(BRITAIN, "open", store).fields
    row, col = np.divmod(places(d, f)[use], 660)
    return *read_cells(store, BRITAIN, row, col), row, col


def heights(p) -> dict[str, np.ndarray]:
    """m over the stream. `lowest`: the lowest dry habitat with ground in the square. `wettest tenth`: the height under which a tenth of the square's dry land lies, habitat by habitat."""
    k = [p.habitats.index(h) for h in LOW]
    a, z = p.area[:, k], np.where(p.area[:, k] > 0, p.height[:, k], np.inf)
    order = np.argsort(z, 1)
    lies = np.cumsum(np.take_along_axis(a, order, 1), 1) / np.maximum(a.sum(1, keepdims=True), 1e-12)
    tenth = np.take_along_axis(np.take_along_axis(z, order, 1), (lies >= 0.1).argmax(1)[:, None], 1)[:, 0]
    return {"lowest": z.min(1), "wettest tenth": tenth}


def valley(store) -> tuple[np.ndarray, np.ndarray]:
    """For every square of Britain the height over the stream, m, of the lowest of its floodplain, valley floor and lower slope; where it has none, that of the nearest square that has. And which have none."""
    from scipy.ndimage import distance_transform_edt
    from wold.history.guard import BRITAIN

    from wold.store import fetch, load_manifest

    f, names = fetch(BRITAIN, "open", store).fields, [c["name"] for c in load_manifest(store, "open")["classes"]]
    k = [names.index(h) for h in LOW[:3]]
    share, z = np.nan_to_num(f["site_fraction[class]"][..., k]), f["height_over_stream[class]"][..., k]
    low = np.where((share > 0) & np.isfinite(z), z, np.inf).min(-1)
    none = ~np.isfinite(low)
    return low[tuple(distance_transform_edt(none, return_distances=False, return_indices=True))].astype(float), none


def yields(p) -> np.ndarray:
    return (np.vectorize(lambda t: TEXTURES[t][3])(p.texture) * p.area).sum(1)


def paper():
    from wold.sources.ground import BEDROCK, SUPERFICIAL

    p, f, row, col = ground(*sys.argv[2:4])
    z = np.load(two.WATER)
    y, h, bed, sup = yields(p), heights(p), np.nan_to_num(f["bedrock_class"]).astype(int), np.nan_to_num(f["superficial_class"]).astype(int)
    low, none = valley(sys.argv[2])
    h["nearest valley"], bare = low[row, col], none[row, col]
    names = lambda table, i: table[i] if not isinstance(table, dict) else table.get(i, str(i))  # noqa: E731
    top = 1000 * y * (p.area * p.height).sum(1)
    k = p.habitats.index("floodplain")
    groups = {"all": y > 0, "bare chalk": z["chalk"]}
    for i in np.unique(bed[sup == 0]):
        groups[f"bare {names(BEDROCK, i)}"] = (bed == i) & (sup == 0)
    for i in np.unique(sup[sup > 0]):
        groups[f"under {names(SUPERFICIAL, i)}"] = sup == i
    groups["floodplain on a third or more"] = p.area[:, k] >= 1 / 3
    q = lambda v: " ".join(f"{x:6.0f}" for x in np.percentile(v[np.isfinite(v)], [10, 50, 90]))  # noqa: E731
    print("squares of the build basins. Yield; hold by each reading, mm, 10, 50 and 90 % of squares; the engine's own full table, mm, middle; low height, m, middle")
    for name, on in groups.items():
        if on.sum() >= 200:
            print(f"  {name:36s}{on.sum():6d}  {np.median(y[on]):.2f}  lowest {q(1000 * (y * h['lowest'])[on])}   tenth {q(1000 * (y * h['wettest tenth'])[on])}   nearest valley {q(1000 * (y * h['nearest valley'])[on])}   no valley {bare[on].mean():4.0%}   full {np.median(top[on]):6.0f}   {np.median(h['lowest'][on]):.2f}")
    print("which habitat is the lowest:", {n: f"{np.mean(np.where(p.area[:, [p.habitats.index(x) for x in LOW]] > 0, p.height[:, [p.habitats.index(x) for x in LOW]], np.inf).argmin(1) == j):.0%}" for j, n in enumerate(LOW)})
    flat = f["slope"] < 0.5
    print(f"flat squares, under half a degree: {flat.sum()}, hold by the lowest {q(1000 * (y * h['lowest'])[flat])}; squares the tide reaches: {int((np.asarray(p.sea) > -np.inf).sum()) if p.sea is not None else 0}")
    print("\nfloodplain under slow 90 and quick 3 days: depth to the table in December to February and May to August, m, middle; share of plains with it within 0.3 m in winter, by yearly rain")
    has, rain = p.area[:, k] > 0.02, z["rain"]
    for name, hold in (("lowest", 1000 * y * h["lowest"]), ("wettest tenth", 1000 * y * h["wettest tenth"]), ("nearest valley", 1000 * y * h["nearest valley"]), ("150 mm", np.full(len(y), 150.0)), ("one outlet, 45 days", None)):
        kept, _, worst = two.run(z["gain"], 45.0 if hold is None else 90.0, np.full(len(y), two.NEVER) if hold is None else np.maximum(hold, 0.0), 3.0)
        if worst.max() > 1e-7:
            raise ValueError("the books do not balance")
        month = kept.reshape(len(y), -1, 12).mean(1) / 1000 / y[:, None]
        w, s = (np.maximum(p.height[:, k] - month[:, m].mean(1), 0) for m in ([11, 0, 1], [4, 5, 6, 7]))
        print(f"  {name:20s}", "  ".join(f"{t}, {int((has & on).sum())}: {np.median(w[has & on]):.2f} {np.median(s[has & on]):.2f} {np.average((w < 0.3)[has & on], weights=p.area[has & on, k]):4.0%}" for t, on in
                                      (("under 650 mm", rain < 650), ("650 to 800", (rain >= 650) & (rain < 800)), ("800 to 1200", (rain >= 800) & (rain < 1200)), ("over 1200", rain >= 1200))))


def choose():
    """Slow and quick for the hold from the map, on slice 8's setting half; then the three arms on slice 8's other half, which has been read."""
    r = two.Rivers(sys.argv[3], sys.argv[4])
    p, _, row, col = ground(*sys.argv[2:4])
    hold = np.where(r.chalk, two.NEVER, 1000 * yields(p) * valley(sys.argv[2])[0][row, col])
    np.savez(two.OUT / "hold_from_ground.npz", hold=hold)

    def flow(slow, h, quick):
        _, out, worst = two.run(r.gain, float(slow), h, float(quick))
        if worst.max() > 1e-7:
            raise ValueError("the books do not balance")
        return r.year(out)

    near = (r.w[r.on] > 0).any(0)
    w, gain = r.w, r.gain
    r.w, r.gain = w[:, near], np.ascontiguousarray(gain[near])
    tried = {v: two.loss(r, flow(v[0], hold[near], v[1]), r.on) for v in itertools.product(two.SLOW, two.QUICK)}
    r.w, r.gain = w, gain
    best = sorted(tried, key=tried.get)
    print("least on the setting half (slow, quick days):", [(v, round(tried[v], 3)) for v in best[:6]])
    for j, name in enumerate(("slow", "quick")):
        print(f"  {name}, the best with each held:", {x: round(min(t for v, t in tried.items() if v[j] == x), 2) for x in (two.SLOW, two.QUICK)[j]})
    (two.OUT / "hold_from_ground.json").write_text(json.dumps(dict(zip(("slow", "quick"), best[0], strict=True))))
    fixed = np.where(r.chalk, two.NEVER, 150.0)
    arms = {"hold from the map": flow(best[0][0], hold, best[0][1]), "hold 150 mm, slice 8": flow(90, fixed, 3), "one outlet, 45 days": flow(45, np.full(len(gain), two.NEVER), 1)}
    for t, on in {"setting half": r.on, "slice 8's other half, KNOWN": ~r.on, "of it under 800 mm": ~r.on & (r.rain < 800), "of it chalk": ~r.on & (r.rock == 0)}.items():
        print(f"  {t}, {on.sum()}")
        for name, v in arms.items():
            r.say(name, v, on)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    nb.set_num_threads(4)
    {"set": choose}.get(sys.argv[1], globals().get(sys.argv[1]))()
