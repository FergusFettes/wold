"""Building #18: glacial till lateral drainage at measured hillside speeds instead of clay-core scaling.

uv run python experiments/till_side.py grow IN.npz STORE OUT.npz PROCESSES SEEDS ARM ... [squares=N]
    ARM is SOIL:SIDE:CLOGS, e.g. shut:6.0:5000, shut:6.0:0, 0.2:6.0:5000, 0.2:6.0:0, shut:0.81:0, 0.2:0.81:0
    Grows only squares whose pre-Holocene drift is till or other_diamicton (2,240 of 7,971 build squares).
uv run python experiments/till_side.py score IN.npz STORE WAYS.npz COUNTRIES.geojson TILL.npz HD.npz WARM.npz SEEDS.npz
uv run python experiments/till_side.py bridge IN.npz STORE WAYS.npz COUNTRIES.geojson WARM.npz SEEDS.npz

Only the peat map's building part (`part == 1`) is read, with England's 36 squares in sealed probe blocks excluded from southern deep-peat rows."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import blanket
import numpy as np
import pan_nation
import peat_deep
import peat_sample
import pit_layer
import tight_leak
from finer_peat import right

from wold.engine import storage
from wold.engine.held import PERCH_DEPTH_M
from wold.engine.params import TEXTURES
from wold.history import nation, peat
from wold.history.guard import before
from wold.sources.ground import DRIFT_UNITS, SUPERFICIAL

TILL_CLASSES = ("till", "other_diamicton")
SLOPE_BINS = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 25), (25, 90))


def _parse(arm: str) -> tuple[str, float, float]:
    soil, side, clogs = arm.split(":")
    return soil, float(side), float(clogs)


def _till_mask(store, at: np.ndarray) -> np.ndarray:
    r, c = at.T
    sup = np.nan_to_num(before(store)["superficial_class"][r, c]).astype(int)
    return np.isin(sup, [SUPERFICIAL.index(k) for k in TILL_CLASSES])


def one(args):
    path, s, way, tan, arm, seed = args
    soil, side_k, clogs = _parse(arm)
    with np.load(path) as z:
        p, at = nation.take(z, s)
    n = (len(s), 1)
    p = replace(p, to_channel=way, slope=tan[:, None], tight=np.full(n, soil == "shut"))
    if soil != "shut":
        p = replace(p, perch=np.full(n, PERCH_DEPTH_M), perch_leak=np.full(n, float(soil)))
    bog, lost = peat.bogs(
        p,
        lambda age: {k: v[1:2] if k == "pet" else v for k, v in at(age).items()},
        1,
        seed=seed,
        washes=peat.WASHED,
        warmest=peat.BLANKET_WARMEST,
        side_k=side_k,
        clogs=clogs,
        clayey=np.zeros(len(s), bool),
        **nation.month(20),
    )
    if not lost < 1e-7 or not np.isfinite(bog).all():
        raise ValueError(f"{arm}, seed {seed}: water loss {lost} mm or non-finite peat depth")
    return bog[-1, 0], lost


def grow(path, store, out, processes, seeds, *arms):
    q, f = np.load(peat_sample.PICKED), tight_leak.ground(store)
    few = [int(a.split("=")[1]) for a in arms if a.startswith("squares=")]
    arms, seeds = [a for a in arms if "=" not in a], [int(v) for v in seeds.split(",")]
    s, (way, tan, _, there) = q["square"], f["parts"]
    mask = _till_mask(store, q["at"])
    some = mask.copy()
    if few:
        pick = np.random.default_rng(1).permutation(np.flatnonzero(mask))[: few[0]]
        some[:] = False
        some[pick] = True
    i, k = np.nonzero(there & some[:, None])
    bits = np.array_split(np.random.default_rng(0).permutation(len(i)), max(1, len(i) // 200))
    bog = np.full((len(seeds), len(arms), *way.shape), np.nan, "f4")
    with ProcessPoolExecutor(int(processes)) as pool:
        for a, seed in enumerate(seeds):
            worst = 0.0
            t, jobs = time.time(), [(n, b) for n in range(len(arms)) for b in bits]
            for (n, b), (got, lost) in zip(
                jobs,
                pool.map(one, [(path, s[i[b]], way[i[b], k[b]], tan[i[b], k[b]], arms[n], seed) for n, b in jobs]),
                strict=True,
            ):
                bog[a, n][i[b], k[b]] = got
                worst = max(worst, lost)
            print(f"seed {seed}: maximum water loss {worst} mm", flush=True)
            np.savez_compressed(
                out,
                at=q["at"],
                mask=some,
                arms=np.array(arms),
                seeds=np.array(seeds[: a + 1]),
                bog=bog[: a + 1],
            )
            print(
                f"seed {seed}: {some.sum():,} till squares, {len(i):,} fifths, {time.time() - t:.0f} s; % fifths >=0.1m / >=0.4m:",
                {v: [round(100 * float((bog[a, n][i, k] >= d).mean()), 1) for d in (peat.BOG_M, peat_deep.DEEP)] for n, v in enumerate(arms)},
                flush=True,
            )


def _targets(g, countries):
    r, c = g.at.T
    with np.load(pan_nation.PEAT) as m:
        assert (m["part"][r, c] == 1).all()
        mapped = m["percent"][r, c] >= 50
    eng, wal = (v & ~peat_deep.shut(g.at) for v in peat_deep.england(g.at, countries))
    with np.load(peat_deep.OUT) as z:
        rows = dict(zip(map(tuple, z["at"]), z["share"][:, peat_deep.CUTS.index(peat_deep.DEEP)], strict=True))
        deep = mapped.copy()
        deep[eng] = [rows.get(tuple(v), 0.0) >= 0.5 for v in g.at[eng]]
    scot = g.regions["Scotland"]
    regions = dict(
        GB=g.regions["all"],
        Scotland=scot,
        Scot_hills=scot & g.high[:, 0],
        Scot_low=scot & ~g.high[:, 0],
        England=eng,
        Wales=wal,
        south=eng | wal,
    )
    return mapped, deep, regions


def _bog_share(g, tight_d, hill_d, cut, perch_on=None):
    where = g.high if perch_on is None else perch_on
    part = np.where(g.tight[1], tight_d >= cut, np.where(where, g.held * (hill_d >= cut), 0.0))
    return np.where(g.there, part, 0.0).mean(1) * g.free


def _boot(at, bog, ref, target, wet, drained, n_draws=1000):
    blocks = peat_sample.block(at, 50)
    rows = [np.flatnonzero(blocks == k) for k in np.unique(blocks)]
    rng = np.random.default_rng(18)
    out = []
    for draw in rng.integers(len(rows), size=(n_draws, len(rows))):
        i = np.concatenate([rows[k] for k in draw])
        hit, w = right(bog[i], target[i], wet[i])
        _, dr = right(bog[i], target[i], drained[i])
        rhit, rw = right(ref[i], target[i], wet[i])
        _, rdr = right(ref[i], target[i], drained[i])
        out.append((100 * (bog[i] - target[i]).mean(), hit - w, hit - dr, (hit - w) - (rhit - rw), (hit - dr) - (rhit - rdr)))
    return len(rows), np.percentile(out, [5, 95], axis=0).round(2)


def score(path, store, ways, countries, till_file, hd_file, warm_file, seeds_file):
    g = pit_layer.Ground(path, store, ways, countries, till="first")
    mapped, deep, regions = _targets(g, countries)
    mask = _till_mask(store, g.at)
    r, c = g.at.T
    f_first = tight_leak.ground(store, till="first")
    du = np.nan_to_num(f_first["drift_unit"][r, c]).astype(int)
    sandy_till = mask & (du == DRIFT_UNITS.index("till"))
    clayey_till = mask & ~sandy_till

    with np.load(till_file) as tz, np.load(hd_file) as hz, np.load(warm_file) as wz, np.load(seeds_file) as sz:
        np.testing.assert_array_equal(tz["at"], g.at)
        np.testing.assert_array_equal(hz["at"], g.at)
        np.testing.assert_array_equal(wz["at"], g.at)
        np.testing.assert_array_equal(sz["at"], g.at)
        assert (tz["mask"] == mask).all()
        assert tz["seeds"].tolist() == [0, 1, 2] and hz["seeds"].tolist() == [0, 1, 2]
        tarms, harms = tz["arms"].tolist(), hz["arms"].tolist()
        tbog = {a: tz["bog"][:, tarms.index(a)] for a in tarms}
        hbog = {a: hz["bog"][:, harms.index(a)] for a in harms}
        nbog = np.stack([
            wz["bog"][0, wz["arms"].tolist().index(blanket.ARM)],
            sz["bog"][0, sz["arms"].tolist().index(blanket.ARM)],
            sz["bog"][1, sz["arms"].tolist().index(blanket.ARM)],
        ])

    def splice(base, repl, where):
        return np.where(where[None, :, None], repl, base)

    with np.load(path) as pz, np.load(peat_sample.PICKED) as pq:
        cool = (pz["k_tas"][pq["square"]].max(1) <= peat.BLANKET_WARMEST)[:, None]

    h_shut, h_02 = hbog["0:shut:6.0:14.5"], hbog["0:0.2:6.0:14.5"]
    # Build (tight_depths, hill_depths, perch_mask) per rule: (3, 7971, 5)
    rules = {
        "norway_0.81_0.2": (nbog, nbog, g.high),
        "hd_6.0_shut": (h_shut, h_02, g.high),
        "hd_6.0_0.2": (h_02, h_02, g.high),
        "till_6.0_clog_shut": (splice(h_shut, tbog["shut:6.0:5000"], mask), splice(h_02, tbog["0.2:6.0:5000"], mask), g.high),
        "till_6.0_noclog_shut": (splice(h_shut, tbog["shut:6.0:0"], mask), splice(h_02, tbog["0.2:6.0:0"], mask), g.high),
        "till_6.0_clog_shut_cool": (splice(h_shut, tbog["shut:6.0:5000"], mask), splice(h_02, tbog["0.2:6.0:5000"], mask), cool),
        "till_6.0_noclog_shut_cool": (splice(h_shut, tbog["shut:6.0:0"], mask), splice(h_02, tbog["0.2:6.0:0"], mask), cool),
        "till_6.0_clog_0.2": (splice(h_02, tbog["0.2:6.0:5000"], mask), splice(h_02, tbog["0.2:6.0:5000"], mask), g.high),
        "till_6.0_noclog_0.2": (splice(h_02, tbog["0.2:6.0:0"], mask), splice(h_02, tbog["0.2:6.0:0"], mask), g.high),
        "till_0.81_noclog_shut": (splice(h_shut, tbog["shut:0.81:0"], mask), splice(h_02, tbog["0.2:0.81:0"], mask), g.high),
        "till_0.81_noclog_0.2": (splice(h_02, tbog["0.2:0.81:0"], mask), splice(h_02, tbog["0.2:0.81:0"], mask), g.high),
        "part_till_6_081_shut": (
            splice(splice(h_shut, tbog["shut:6.0:0"], sandy_till), tbog["shut:0.81:0"], clayey_till),
            splice(splice(h_02, tbog["0.2:6.0:0"], sandy_till), tbog["0.2:0.81:0"], clayey_till),
            g.high,
        ),
        "part_till_6_029_shut": (
            splice(h_shut, tbog["shut:6.0:0"], sandy_till),
            splice(h_02, tbog["0.2:6.0:0"], sandy_till),
            g.high,
        ),
        "norway_till_0.81": (splice(nbog, tbog["0.2:0.81:0"], mask), splice(nbog, tbog["0.2:0.81:0"], mask), g.high),
    }

    shares = {
        name: {
            cut: np.stack([_bog_share(g, td[a], hd[a], cut, perch_on) for a in range(3)])
            for cut in (peat.BOG_M, peat_deep.DEEP)
        }
        for name, (td, hd, perch_on) in rules.items()
    }

    print("mapped %:", {k: round(100 * float((deep if k in ("England", "Wales", "south") else mapped)[on].mean()), 2) for k, on in regions.items()})
    for name, by_cut in shares.items():
        print(f"\n=== {name} ===")
        for rname, on in regions.items():
            target, cut = (deep, peat_deep.DEEP) if rname in ("England", "Wales", "south") else (mapped, peat.BOG_M)
            covs, lw, ld, prec = [], [], [], []
            for a in range(3):
                b = by_cut[cut][a, on]
                hit, w = right(b, target[on], g.wet[on])
                _, dr = right(b, target[on], g.drained[on])
                covs.append(round(100 * float(b.mean()), 2))
                prec.append(round(float(hit), 2))
                lw.append(round(float(hit - w), 2))
                ld.append(round(float(hit - dr), 2))
            print(f"  {rname:10s}: cov={covs} prec={prec} lead_wet={lw} lead_dr={ld}")

    print("\n=== Paired 50 km block intervals (5th, 95th) vs norway_0.81_0.2 ===")
    for name in ("hd_6.0_shut", "till_6.0_clog_shut", "till_6.0_noclog_shut", "till_6.0_clog_shut_cool", "till_6.0_noclog_shut_cool", "till_6.0_noclog_0.2", "till_0.81_noclog_shut", "part_till_6_081_shut"):
        print(f"\n--- {name} ---")
        for rname in ("GB", "Scotland", "Scot_hills", "south"):
            on = regions[rname]
            target, cut = (deep, peat_deep.DEEP) if rname == "south" else (mapped, peat.BOG_M)
            for a in range(3):
                nb, pct = _boot(g.at[on], shares[name][cut][a, on], shares["norway_0.81_0.2"][cut][a, on], target[on], g.wet[on], g.drained[on])
                print(f"  {rname:10s} seed {a} ({nb} blk): err={pct[:,0].tolist()} wet={pct[:,1].tolist()} dr={pct[:,2].tolist()} d_wet={pct[:,3].tolist()} d_dr={pct[:,4].tolist()}")

    # Also Scottish hills paired vs hd_6.0_shut to isolate the till-only change
    print("\n=== Scottish hills paired 50 km block intervals vs hd_6.0_shut (isolating till) ===")
    on = regions["Scot_hills"]
    for name in ("till_6.0_clog_shut", "till_6.0_noclog_shut", "till_0.81_noclog_shut", "part_till_6_081_shut"):
        for a in range(3):
            nb, pct = _boot(g.at[on], shares[name][peat.BOG_M][a, on], shares["hd_6.0_shut"][peat.BOG_M][a, on], mapped[on], g.wet[on], g.drained[on])
            print(f"  {name:22s} seed {a}: d_wet={pct[:,3].tolist()} d_dr={pct[:,4].tolist()}")

    # Slope profile on Scottish hills (seed 0)
    print("\n=== Scottish hills by square mean slope (seed 0) ===")
    sq_deg = np.degrees(np.arctan(g.tan))
    for lo, hi in SLOPE_BINS:
        m = on & (sq_deg >= lo) & (sq_deg < hi)
        if not m.any():
            continue
        vals = {k: round(100 * float(shares[k][peat.BOG_M][0, m].mean()), 1) for k in ("norway_0.81_0.2", "hd_6.0_shut", "till_6.0_clog_shut", "till_6.0_noclog_shut", "till_6.0_noclog_0.2")}
        print(f"  {lo:2d}-{hi:2d} deg (n={m.sum():3d}, map={100*mapped[m].mean():4.1f}%): {vals}")

    # Scottish hills split by till vs non-till (seed 0)
    print("\n=== Scottish hills split by till vs non-till (seed 0) ===")
    for lbl, sub in [("till", on & mask), ("non-till", on & ~mask)]:
        vals = {k: round(100 * float(shares[k][peat.BOG_M][0, sub].mean()), 1) for k in ("norway_0.81_0.2", "hd_6.0_shut", "till_6.0_clog_shut", "till_6.0_noclog_shut", "till_6.0_noclog_0.2", "till_0.81_noclog_shut")}
        print(f"  {lbl:8s} (n={sub.sum():3d}, map={100*mapped[sub].mean():4.1f}%): {vals}")


def bridge(path, store, ways, countries, warm_file, seeds_file):
    """Test drained_fifths.yaml's next step: dry-quarter balance bridged by mineral storage over 0.35 m."""
    g = pit_layer.Ground(path, store, ways, countries, till="first")
    mapped, deep, regions = _targets(g, countries)
    _, _, slope, there = pan_nation.parts(store, g.at)
    with np.load(path) as z, np.load(peat_sample.PICKED) as q:
        sq = q["square"]
        np.testing.assert_array_equal(z["at"][sq], g.at)
        monthly = z["k_pr"][sq] - z["k_sun"][sq]
        dry = sum(np.roll(monthly, i, axis=1) for i in range(3)).min(1)
        tex = z["p_texture"][sq, 0]
    loss_q = 365250 * 2.1 * slope / (2 * 140) / 4.0
    sy_mm = np.array([TEXTURES[str(t)][3] * 1000 * PERCH_DEPTH_M for t in tex])
    awc_mod = np.array([sum(storage.available_water(str(t), PERCH_DEPTH_M, "moderate")) for t in tex])
    base = blanket.weights(g, False)
    with np.load(warm_file) as wz, np.load(seeds_file) as sz:
        nbog = np.stack([
            wz["bog"][0, wz["arms"].tolist().index(blanket.ARM)],
            sz["bog"][0, sz["arms"].tolist().index(blanket.ARM)],
            sz["bog"][1, sz["arms"].tolist().index(blanket.ARM)],
        ])
    for sname, store_mm in [("none", np.zeros(len(tex))), ("drainable_sy", sy_mm), ("awc_moderate", awc_mod), ("awc_plus_sy", awc_mod + sy_mm)]:
        ok = (dry[:, None] + store_mm[:, None] - loss_q) > 0
        print(f"\n=== dry-quarter bridge: {sname} ===")
        for rname, on in regions.items():
            target, cut = (deep, peat_deep.DEEP) if rname in ("England", "Wales", "south") else (mapped, peat.BOG_M)
            covs, lw, ld = [], [], []
            for a in range(3):
                b = (base[on] * (nbog[a, on] >= cut) * ok[on]).sum(1)
                hit, w = right(b, target[on], g.wet[on])
                _, dr = right(b, target[on], g.drained[on])
                covs.append(round(100 * float(b.mean()), 2))
                lw.append(round(float(hit - w), 2))
                ld.append(round(float(hit - dr), 2))
            print(f"  {rname:10s}: cov={covs} lead_wet={lw} lead_dr={ld}")


if __name__ == "__main__":
    {"grow": grow, "score": score, "bridge": bridge}[sys.argv[1]](*sys.argv[2:])
