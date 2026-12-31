"""Rivers say 45 days and Dutch wells say 1,000: are they the same thing, and can both be true? (experiments/two_times.yaml). Arithmetic; nothing is scored.

uv run python experiments/two_times.py units            # what each number is a time of, by texture and by rock
uv run python experiments/two_times.py slab             # one strip of ground between streams: what the river sees and what a well sees
uv run python experiments/two_times.py streams          # half the way between mapped streams, and what ground must carry for 45 days
uv run python experiments/two_times.py dutch            # the frozen Dutch rule: its flow by season, and the same ground without ditches
uv run python experiments/two_times.py britain STORE    # where the level would stand on British low ground, drained and not
uv run python experiments/two_times.py rivers NRFA_FOLDER  # how far the build gauges swing
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from wold.engine.params import ROCK_WATER, TEXTURES, VALUE

SLOW = 1000.0  # days, height over flow: the frozen Dutch rule (standing_table.yaml)
PI2 = np.pi**2
ODD = 2 * np.arange(400) + 1.0  # the strip's modes


def units():
    memory = VALUE["recession_days"]
    print("R: height over flow, days. M: how fast a store runs down, days. M = yield times R\n\n              yield   wold: M   so R      the Dutch rule: R   so M")
    for name, (*_, sy) in TEXTURES.items():
        print(f"  {name:12s}{sy:5.2f}{memory:9.0f}{memory / sy:8.0f}{SLOW:16.0f}{SLOW * sy:10.0f}")
    print("\nBritish wells by rock, set on wells alone (rock_water.yaml)")
    for name in ("chalk", "limestone", "sandstone", "unconsolidated_tertiary", "mudstone_shale"):
        m, sy = ROCK_WATER[name]
        print(f"  {name:24s}yield {sy:.3f}  M {m:4.0f}  so R {m / sy:5.0f}")
    print(f"\nlevel over the stream at a steady 250 mm a year, m: wold on sand {0.25 / 365 * memory / 0.26:.2f}, silt loam {0.25 / 365 * memory / 0.08:.2f}; R of 1,000 days {0.25 / 365 * SLOW:.2f}")


def flow_time(u, steady: bool):
    """The river's own time to run down, -Q / Q', as a share of the slowest time of the strip, `u` of those times after the rain stopped. After a wet season that had settled, or after one day's rain."""
    w, e = (1 / ODD**2 if steady else np.ones(len(ODD))), np.exp(-(ODD**2) * u)
    return (w * e).sum() / (w * ODD**2 * e).sum()


def well_time(u, x, steady: bool):
    """The same for the water in a well `x` of the way to the divide."""
    w = np.sin(ODD * np.pi * x / 2) * (1 / ODD**3 if steady else 1 / ODD)
    e = np.exp(-(ODD**2) * u)
    return (w * e).sum() / (w * ODD**2 * e).sum()


def slab():
    print("a strip from stream to divide, L wide, that carries T: slowest time M = 4 yield L^2 / (pi^2 T). Steady height over flow R is L^2 / 3T in the mean and L^2 / 2T at the divide")
    print(f"so yield times R is {PI2 / 12:.2f} M in the mean and {PI2 / 8:.2f} M at the divide. One strip cannot part them further")
    for sy, name in ((0.26, "sand"), (0.21, "loamy sand")):
        m = SLOW * sy / (PI2 / 12)
        print(f"\n{name}: R of {SLOW:.0f} asks M of {m:.0f} days. The time each seems to have, by days since the rain stopped")
        for steady, what in ((True, "after a settled wet season"), (False, "after one day's rain on level ground")):
            print(f"  {what}")
            for label, f in (("river", lambda u, s=steady: flow_time(u, s)), ("well at half way", lambda u, s=steady: well_time(u, 0.5, s)), ("well at the divide", lambda u, s=steady: well_time(u, 1.0, s))):
                got = [f(d / m) * m for d in (5, 10, 20, 30, 60, 120)]
                print(f"    {label:20s}", "  ".join(f"{g:6.0f}" if 0 < g < 9999 else "  still" for g in got))
    print("    days since:            5      10      20      30      60     120")


def streams():
    from wold.grid import Grid
    from wold.sources import Raw
    from wold.sources.ground import river_courses

    raw = Raw.default(download=False)
    print("half the way between mapped rivers (OS Open Rivers, 50 m pixels), km, in 20 km boxes; the T that gives 45 days there, m2 a day, for a yield of 0.26, 0.08 and 0.02")
    for name, x, y in (("Lambourn", 430000, 160000), ("Vale of York", 440000, 440000), ("Fens", 530000, 280000), ("Weald clay", 510000, 120000), ("Norfolk", 590000, 300000), ("Tarland", 340000, 790000), ("Eden", 340000, 540000)):
        on = np.asarray(river_courses(raw, Grid("EPSG:27700", 50, x, y, x + 20000, y + 20000))) > 0
        km = on.sum() * 0.05 * 1.13  # a slanting line crosses fewer pixels than its length
        half = 400 / km / 2
        print(f"  {name:14s}{half:5.2f}", [round(4 * sy * (1000 * half) ** 2 / (PI2 * 45)) for sy in (0.26, 0.08, 0.02)])
    print("what 10 m of each ground carries by wold's own K, m2 a day:", {k: round(v[2] / 1000 * 10, 2) for k, v in TEXTURES.items()})


def dutch():
    import dutch_table as dt
    import standing_table as st

    d, _ = dt.ready()
    q = st.off_clay(d)
    w = st.Wells(d, q)
    print(f"{q.sum()} opened wells off clay. Depth, m, winter and summer; share of wells within 0.1 and 0.3 m of the surface in the middle winter; flow, mm a year, to main water, ditches and off the top; December to February over June to August, all wells together")
    for name, how in (("as frozen, with ditches", st.rule(w, **st.FROZEN)), ("no ditches, R 1,000", {"slow": SLOW}), ("no ditches, R 2,000", {"slow": 2 * SLOW}), ("no ditches, wold's M 45", {"slow": 45 / w.sy})):
        out, flux, worst = w.run(**how)
        if worst.max() > 1e-7:
            raise ValueError("the books do not balance")
        s = dt.summary(out.reshape(len(out), dt.N, 12)[:, dt.SEEN])
        f = flux.reshape(len(out), dt.N, 12, 5).mean((0, 1))
        total = f[:, 1:4].sum(1)
        print(f"  {name:26s}{np.median(s['winter']):5.2f}{np.median(s['summer']):6.2f}  wet {np.mean(s['winter'] < 0.1):4.0%}{np.mean(s['winter'] < 0.3):5.0%}  flow {f[:, 1:4].sum(0).round().astype(int).tolist()}  winter over summer {total[[11, 0, 1]].sum() / total[5:8].sum():.1f}  evaporation {f[:, 4].sum():.0f}")
    print("  ground over the main water, m, 10, 50 and 90 %:", np.percentile(w.z, [10, 50, 90]).round(2).tolist())


def britain():
    from wold import habitat
    from wold.engine.site import read_cells
    from wold.store import fetch

    store = sys.argv[2]
    for name, x, y in (("Fens", 530000, 280000), ("Vale of York", 440000, 440000), ("Lambourn", 430000, 160000), ("Norfolk", 590000, 300000), ("Weald clay", 510000, 120000), ("Eden", 340000, 540000)):
        box = (x, y, x + 20000, y + 20000)
        got = fetch(box, "open", store).fields
        land = np.argwhere(np.isfinite(got["pr"]).all(-1))
        p, f = read_cells(store, box, land[:, 0], land[:, 1])
        r = habitat.runoff(f["pr"], f["pet"]) / 1000 / 365  # m a day
        sy = np.array([[TEXTURES[t][3] for t in row] for row in p.texture])
        print(f"{name}: {np.median(r) * 365000:.0f} mm a year leaves. By habitat: ground over the stream, m; level by wold's 45 days, by R 1,000 and by R 2,000 without ditches; share of the ground they would stand over")
        for h in ("floodplain", "valley_floor", "lower_slope"):
            k = p.habitats.index(h)
            a, z = p.area[:, k], p.height[:, k]
            if a.sum() > 0:
                level = [r * 45 / sy[:, k], r * SLOW, r * 2 * SLOW]
                on = a > 0
                print(f"    {h:14s}{100 * a.sum() / p.area.sum():4.0f} % of land  {np.median(z[on]):5.2f}  ", [round(float(np.median(v[on])), 2) for v in level], [f"{(a * (v > z)).sum() / a.sum():.0%}" for v in level])


def rivers():
    """Winter over summer flow of the build gauges, read as shares only."""
    import csv

    root = Path(sys.argv[2])
    part = {r["id"]: r["part"] for r in csv.DictReader((Path(__file__).parents[1] / "checks/data/river_gauges.csv").open())}
    got = [float(r["djf_q"]) / float(r["jja_q"]) for r in csv.DictReader((root / "river_flows.csv").open()) if part.get(r["id"]) == "build"]
    print(f"{len(got)} build gauges, December to February over June to August, 10, 50 and 90 %:", np.percentile(got, [10, 50, 90]).round(1).tolist())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    globals()[sys.argv[1]]()
