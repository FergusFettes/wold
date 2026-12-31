"""Water that leaves a shut floor sideways: through the place's table, as now, or straight on (side_flow.yaml, issue #167). Build gauges only.

uv run python experiments/side_flow.py run now|straight     # check 3.16's own run with the option off or on, kept river by river in out/side-flow/; about a minute, 5.5 GB, one at a time
uv run python experiments/side_flow.py score                # rivers with bog over a tenth of their basin apart
uv run python experiments/side_flow.py bogs     # the kilometre squares of six British bogs, and the ground beside the bog there, by the model alone; no measured level is read
uv run python experiments/side_flow.py beside   # squares with a shut floor under bog, or under floodplain alone: what the ground beside it and the stream lose; average year
WOLD_RAW_PATH and WOLD_GB_STORE set, as for checks/engine_rivers.py"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
import engine_rivers as check  # noqa: E402
from rivers_data import factor  # noqa: E402

OUT = Path(__file__).parents[1] / "out" / "side-flow"
BOGGY = 0.1  # of the basin: hillwater's line


def run(arm):
    """The check's own steps (engine_rivers.run), keeping each river's months, in mm, and what its basin is made of."""
    import numba as nb

    from wold import habitat, rivers
    from wold.engine import Engine
    from wold.engine.site import read_cells
    from wold.grid import Grid
    from wold.history.guard import BRITAIN
    from wold.history.start import to_channel
    from wold.sources import Raw
    from wold.sources.climate import sunny
    from wold.sources.records import haduk_years
    from wold.store import fetch, load_manifest

    nb.set_num_threads(4)
    ids, real = check.rivers_of("build")
    d, f, raw = np.load(check.BASINS), fetch(BRITAIN, "open", check.STORE).fields, Raw.default(download=False)
    mine = {str(int(v)): k for k, v in enumerate(d["id"])}
    share, at = d["km2"][[mine[i] for i in ids]].astype(float), check.squares(d, f)
    pet = sunny(raw, Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(f["elevation"].astype(float))).reshape(-1, 12)
    dry = [not c["treeless"] for c in load_manifest(check.STORE, "open")["classes"]]
    land = np.nan_to_num(f["site_fraction[class]"][..., dry]).sum(-1).ravel() > 0
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & (at >= 0))
    use = use[np.isfinite(pet[at[use]]).all(1) & land[at[use]]]
    row, col = np.divmod(at[use], f["elevation"].shape[1])
    air = d["tas"][use].astype(float), d["pr"][use].astype(float), pet[at[use]].astype(float)
    years = haduk_years(raw, col * 1000 + 500.0, (1229 - row) * 1000 + 500.0, f["dtr"].reshape(-1, 12)[at[use]].astype(float))
    p, _ = read_cells(check.STORE, BRITAIN, row, col)
    e = Engine(replace(p, to_channel=to_channel(check.NETWORK, np.c_[row, col])), ["detailed"], ["simple"], ["off"], cover="grass", side_passes={"now": False, "straight": True}[arm])
    w = share[:, use] / share[:, use].sum(1, keepdims=True)
    all_ = e.places.area.sum(-1)
    floor = (e._base.reshape(-1, *e.places.area.shape)[-1] > 0) & (e.places.area > 0)
    part = {k: w @ (np.where(v.reshape(-1, *e.places.area.shape)[-1] & floor, e.places.area, 0).sum(-1) / all_) for k, v in (("bog", e.boggy), ("plain", e.silty), ("floor", np.ones_like(e.silty)))}
    made = w @ rivers.to_year(check.sent(e, air, years), habitat.runoff(*air[1:]))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{arm}.npz", id=ids, real=real, made=made, rain=w @ air[1].sum(1), **part)
    print(arm, len(ids), "rivers;", check.miss(made / made.mean(1, keepdims=True), real))


def late(v) -> np.ndarray:
    """Day of the year on which a river's yearly wave stands highest."""
    a = np.angle(v @ np.exp(2j * np.pi * (np.arange(12) + 0.5) / 12))
    return (a / (2 * np.pi) * 365.25) % 365.25


def apart(a, b) -> np.ndarray:
    return (a - b + 182.6) % 365.25 - 182.6


def score():
    now, straight = (np.load(OUT / f"{k}.npz") for k in ("now", "straight"))
    assert (now["id"] == straight["id"]).all()
    real, rng = now["real"], np.random.default_rng(0)
    made = {k: v["made"] / v["made"].mean(1, keepdims=True) for k, v in (("now", now), ("straight", straight))}
    print(f"year's flow moved by {np.abs(straight['made'].sum(1) / now['made'].sum(1) - 1).max():.1e} at most; bog share of basins, quarters", np.quantile(now["bog"], [0.25, 0.5, 0.75, 1]).round(2))
    for name, q in ((f"bog over {BOGGY:.0%}", now["bog"] > BOGGY), ("bog over 30%", now["bog"] > 0.3), ("the rest", now["bog"] <= BOGGY), ("all", now["bog"] >= 0)):
        print(f"\n{name}: {q.sum()} rivers, rain {np.median(now['rain'][q]):.0f} mm")
        print("  measured      " + " ".join(f"{v:5.2f}" for v in np.median(real[q], 0)))
        months = {}
        for k, v in made.items():
            m, out, within = check.miss(v[q], real[q])
            months[k] = np.abs(v - real).mean(1)[q]
            s = check.swing(np.maximum(v[q], 1e-12)) / check.swing(real[q])
            print(f"  {k:13s} " + " ".join(f"{x:5.2f}" for x in np.median(v[q], 0)))
            print(f"    months out {m:.3f}; winter over summer {out:.2f} times out, {within:.0%} within 1.5, made over measured {np.median(s):.2f}; days late {np.median(apart(late(v[q]), late(real[q]))):.0f}; April {np.median(v[q, 3] / real[q, 3]):.2f}, October {np.median(v[q, 9] / real[q, 9]):.2f},"
                  f" June to August {np.median(v[q, 5:8].mean(1) / real[q, 5:8].mean(1)):.2f} of measured; nothing in summer {(v[q, 5:8].mean(1) <= 0).sum()}")
        d = months["straight"] - months["now"]
        draw = rng.integers(len(d), size=(4000, len(d)))
        f = {k: np.log(factor(np.maximum(check.swing(np.maximum(v[q], 1e-12)), 0), check.swing(real[q]))) for k, v in made.items()}
        g = f["straight"] - f["now"]
        for what, x in (("months out", d), ("log of winter over summer out", g)):
            print(f"  straight less now, {what}: middle {np.median(x):+.3f} ({' to '.join(f'{v:+.3f}' for v in np.quantile(np.median(x[draw], 1), [0.05, 0.95]))}); nearer at {(x < 0).sum()} of {len(x)}")


SIX = ("whim", "auchencorth", "cross_lochs", "portmoak", "whitendale", "whixall")


def bogs():
    """wold's default engine on the national store, twenty recorded years after five to settle."""
    import yaml
    from pyproj import Transformer

    from wold.engine import Engine, Record, Weather
    from wold.engine.site import read
    from wold.sources import Raw
    from wold.sources.records import terraclimate

    from wold.history.start import to_channel

    raw = Raw.default(download=False)
    book = yaml.safe_load((Path(__file__).parent / "bogs.yaml").read_text())
    sites = {k: s for block in ("sites", "second") for k, s in (book.get(block) or {}).items() if k in SIX}
    assert len(sites) == len(SIX)
    points = [(k, float(s["x"]), float(s["y"])) for k, s in sites.items()]
    p, f = read([check.STORE] * len(points), points)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    record = Record.of([terraclimate(raw, *to.transform(x, y)) for _, x, y in points])
    far = to_channel(check.NETWORK, np.array([(1229 - int(y // 1000), int(x // 1000)) for _, x, y in points]))
    n = min(20, len(record.years))
    w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(n)[None], np.zeros(1, int), ["simple"])
    said = {}
    for on in (False, True):
        e, out = Engine(replace(p, to_channel=far), ["detailed"], ["simple"], ["off"], cover="grass", side_passes=on), []
        for y in range(-5, n):
            o = e.year(w.year(max(y, 0)), keep=True)["months"]
            if y >= 0:
                out.append(o["deep"][0])
        if np.abs(e.residual()).max() > 1e-6:
            raise ValueError("the books do not balance")
        said[on] = np.stack(out)
    bog = e.boggy.reshape(-1, *p.area.shape)[-1] & (p.area > 0)
    for j, (k, *_) in enumerate(points):
        for what, q in (("bog", bog[j]), ("beside it", (p.area[j] > 0) & ~bog[j])):
            if not q.any():
                print(f"{k:14s} {what:9s} none")
                continue
            a, b = (np.average(v[:, j, q], axis=1, weights=p.area[j, q]) for v in (said[False], said[True]))
            print(f"{k:14s} {what:9s} {p.area[j, q].sum():4.0%} of the place; summer {a[:, 5:8].mean():.3f} now, {b[:, 5:8].mean():.3f} straight; winter {a[:, [11, 0, 1]].mean():.3f}, {b[:, [11, 0, 1]].mean():.3f} m; a month moves by {np.abs(b - a).max():.3f} at most")


def beside():
    from wold.history.guard import BRITAIN
    from wold.sources.ground import SUPERFICIAL
    from wold.store import fetch, load_manifest

    f = fetch(BRITAIN, "open", check.STORE).fields
    ok = (np.nan_to_num(f["site_fraction[class]"])[..., 1:].sum(-1) > 0.9) & np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1)
    peat = f["superficial_class"] == SUPERFICIAL.index("peat")
    h = [c["name"] for c in load_manifest(check.STORE, "open")["classes"]].index("floodplain")
    for what, on_ in (("PEAT ON THE MAP", ok & peat), ("FLOODPLAIN, NO PEAT", ok & ~peat & (np.nan_to_num(f["site_fraction[class]"][..., h]) > 0.05))):
        print(what)
        _beside(f, *np.nonzero(on_))


def _beside(f, r, c):
    from wold.engine import Engine
    from wold.engine.site import read_cells
    from wold.history.guard import BRITAIN
    from wold.history.start import to_channel

    k = np.random.default_rng(7).choice(len(r), min(3000, len(r)), replace=False)
    p, g = read_cells(check.STORE, BRITAIN, r[k], c[k])
    p = replace(p, to_channel=to_channel(check.NETWORK, np.c_[r[k], c[k]]))
    w = {q: np.asarray(g[q], float)[None] for q in ("tas", "pr", "pet")}
    for downhill in (False, True):
        deep, flow = {}, {}
        for on in (False, True):
            e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=on, downhill=downhill)
            for _ in range(8):
                was = e.books[0, :, 3].copy()
                o = e.year(w, keep=True)["months"]
            deep[on], flow[on] = o["deep"][0], e.books[0, :, 3] - was
        floor = (e._base.reshape(-1, *p.area.shape)[-1] > 0) & (p.area > 0)
        mixed = floor.any(1) & ((p.area > 0) & ~floor).any(1)
        a, b = flow[False], flow[True]
        print(f"downhill {downhill}: {floor.any(1).sum()} squares with a floor, {mixed.sum()} with other ground beside it; year's stream moved by {np.abs(b - a).max():.1f} mm at most, {np.median(np.abs(b - a)):.2f} in the middle")
        for h, name in enumerate(p.habitats):
            q = floor.any(1) & (p.area[:, h] > 0)
            if q.sum() < 20:
                continue
            has = floor[q, h].mean()
            a, b = (deep[v][q, h][:, 5:8].mean(1) for v in (False, True))
            u, v = (deep[x][q, h][:, [11, 0, 1]].mean(1) for x in (False, True))
            print(f"  {name:12s} {q.sum():4d} squares, floor under {has:.0%}: summer water {np.median(a):.2f} m now, {np.median(b):.2f} straight, deeper by over 0.1 m at {(b - a > 0.1).mean():.0%}; winter {np.median(u):.2f}, {np.median(v):.2f}, {(v - u > 0.1).mean():.0%}")


if __name__ == "__main__":
    {"run": run, "bogs": bogs, "score": score, "beside": beside}[sys.argv[1]](*sys.argv[2:])
