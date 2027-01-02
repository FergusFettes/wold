"""Build-panel comparison of bog slow-water options beside `side_passes=True` (issue #167, `experiments/bog_side_flow.yaml`).

Evaluates:
  0. Wet-bog step-size & `spill_last` invariance on 30 wet blanket-bog cells (`rain > 1800 mm`).
  1. 43 boggy build rivers (`bog > 10%`, split into 32 with `10-30%` bog and 11 with `bog > 30%`, plus the 11 split by
     sedimentary vs igneous/metamorphic rock) over 20 HadUK build anomaly years + Makkink `rsds` PET across:
     - `now` (`side_passes=False`), `straight` (`side_passes=True`), `straight_sl` (`spill_last=True` control)
     - `bfi_45` (`side_passes=True, bog_baseflow=VALUE["bog_bfi"]` = 0.226, Boorman et al. 1995 Table 3.8, into square's 45-day table)
     - `bfi_90`, `bfi_122` (`rivers.RECORDED_DAYS`), `bfi_180` (dedicated slow bog store `bog_baseflow_days`), plus ±1 s.e. band `0.192..0.260`
     - `downhill` routing (`downhill_now`, `downhill_str`, `downhill_bfi122`)
     - 2x2 factorials with `rock_table` (plus recession-only `rock_rec` and yield-only `rock_sy` decompositions) and `passes=2`
     - vertical catotelm seepage falsification arms (`0.038..1.08` mm/day with `spill_last=True`, plus `0.16`/`0.50` mm/day with `spill_last=False`)
  2. All 195 build rivers (average year, Makkink PET), including non-boggy floodplain rivers (`plain > 10%`).
  3. Six open British bogs (`experiments/bogs.yaml`, matched stats, including `downhill` check).
  4. Riverbanks on 1,000 mapped peat squares (`table="simple"` vs `table="river"`, tracking `table` and `bog_slow`).
  5. Lake District 10x10 km `MapGround(bog_water=True)` box (conservation + save/resume check).
  6. Tight mineral hillslopes (`clay_loam` vs 6.0 m/day till, `side_passes x downhill`).

Usage:
  uv run python experiments/bog_side_flow.py STORE NETWORK BASINS HADUK MONTHLY_BUILD
"""

import csv
import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numba as nb
import numpy as np
import yaml
from scipy.spatial import cKDTree

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from rivers_data import factor  # noqa: E402

from wold import habitat, rivers  # noqa: E402
from wold.engine import Engine, Places  # noqa: E402
from wold.engine.params import DAYS as MONTH_DAYS, ROCK_WATER, VALUE  # noqa: E402
from wold.engine.site import read, read_cells  # noqa: E402
from wold.exchange import MapGround  # noqa: E402
from wold.history.guard import BRITAIN  # noqa: E402
from wold.history.start import to_channel  # noqa: E402
from wold.sources.climate import DAYS, steam  # noqa: E402
from wold.sources.ground import SUPERFICIAL  # noqa: E402
from wold.store import fetch, load_manifest  # noqa: E402

BOGGY = 0.1
BFI = VALUE["bog_bfi"]  # 0.226, Boorman et al. 1995 IH Report 126 Table 3.8 final bounded regression
BFI_SE = 0.034  # Boorman et al. 1995 Table 3.4 HOST class 29 s.e.
SLOW_DAYS = rivers.RECORDED_DAYS  # 122.0 days, wold's measured British slow-store recession when quickflow passes straight
LAKES = (327_000, 507_000, 337_000, 517_000)


def build_only_ids(basins_ids) -> list[str]:
    """Strictly restrict to part=='build' gauges in checks/data/river_gauges.csv."""
    allowed = {r["id"] for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    ids = [str(int(v)) for v in basins_ids]
    if not set(ids) <= allowed:
        raise ValueError("basins file contains non-build gauges")
    return ids


def load_monthly(path: Path, ids: list[str]) -> np.ndarray:
    total = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            total.setdefault((int(r["id"]), int(r["month"][5:]) - 1), []).append(float(r["m3s"]))
    arr = np.array([[np.mean(total.get((int(i), m), np.nan)) for m in range(12)] for i in ids])
    if not np.isfinite(arr).all():
        raise ValueError("missing monthly flows for build gauges")
    return arr / arr.mean(1, keepdims=True)


def makkink(tas: np.ndarray, rsds: np.ndarray, elev: np.ndarray) -> np.ndarray:
    """Reference grass PET (mm/month) from stored solar radiation and temperature (Makkink 1957)."""
    delta = 4098 * steam(tas) / (tas + 237.3) ** 2
    gamma = 0.665e-3 * 101.3 * ((293 - 0.0065 * np.nan_to_num(elev)[:, None]) / 293) ** 5.26
    return np.maximum(0.65 * (delta / (delta + gamma)) * (rsds / 2.45) * DAYS, 0.0)


def haduk_anomalies(h, x_m: np.ndarray, y_m: np.ndarray, years: slice = slice(-20, None)):
    _, idx = cKDTree(np.c_[h["e"], h["n"]]).query(np.c_[x_m, y_m])
    tas_y, pr_y = h["tas"][years], h["rainfall"][years]
    dtas = tas_y - tas_y.mean(0, keepdims=True)
    rpr = pr_y / np.maximum(pr_y.mean(0, keepdims=True), 1.0)
    rpet = np.clip(1.0 + 0.03 * dtas, 0.7, 1.4)
    return idx, dtas, rpr, rpet


def swing(v: np.ndarray) -> np.ndarray:
    return v[:, [11, 0, 1]].mean(1) / v[:, 5:8].mean(1)


def miss(made: np.ndarray, real: np.ndarray) -> tuple[float, float, float]:
    with np.errstate(divide="ignore"):
        out = factor(np.maximum(swing(np.maximum(made, 1e-12)), 0), swing(real))
    return float(np.median(np.abs(made - real).mean(1))), float(np.median(out)), float((out <= 1.5).mean())


def late(v: np.ndarray) -> np.ndarray:
    a = np.angle(v @ np.exp(2j * np.pi * (np.arange(12) + 0.5) / 12))
    return (a / (2 * np.pi) * 365.25) % 365.25


def apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a - b + 182.6) % 365.25 - 182.6


def check_residual(e: Engine, limit: float = 1e-7) -> float:
    """Enforce project water-conservation bound (<= 1e-7) and reject non-finite residuals."""
    res = np.abs(e.residual())
    if not np.isfinite(res).all():
        raise ValueError("non-finite water residual")
    worst = float(res.max())
    if worst > limit:
        raise ValueError(f"water residual {worst:.2e} exceeds {limit:.0e}")
    return worst


def run_multiyear(e: Engine, air, idx, dtas, rpr, rpet, settle: int = 3) -> np.ndarray:
    tas, pr, pet = air
    ny = dtas.shape[0]
    out = np.zeros_like(tas)
    for y in range(-settle, ny):
        yi = max(y, 0)
        e.year({"tas": (tas + dtas[yi, :, idx])[None], "pr": (pr * rpr[yi, :, idx])[None], "pet": (pet * rpet[yi, :, idx])[None]})
        if y >= 0:
            out += e.sent[0] / ny
    check_residual(e)
    return out


def apply_rock_mode(e: Engine, mode: str | None) -> None:
    """Isolate ROCK_WATER recession days ('rec') vs specific yield ('sy') on an engine."""
    if mode is None:
        return
    if mode == "rec":
        for j, rock in enumerate(e.places.rock):
            if rock in ROCK_WATER:
                e._recession[..., j] = ROCK_WATER[rock][0]
    elif mode == "sy":
        e._recession[:] = VALUE["recession_days"]
    else:
        raise ValueError(f"unknown rock mode {mode!r}")


def parse_bogs_measured(book: dict) -> dict[str, dict]:
    """Extract each bog's published primary level statistic (mean, or median where only median is published) and mean annual lowest."""
    raw = {k: v for block in ("measured", "second_measured") for k, v in (book.get(block) or {}).items()}
    out = {}
    for k, m in raw.items():
        if "mean" in m:
            stat, level = "mean", float(m["mean"])
        else:
            stat, level = "median", float(str(m["median"]).split()[-1])
        low = float(np.mean(list(m["lowest"].values()))) if "lowest" in m else None
        out[k] = {"stat": stat, "level": level, "low": low, "share_010": float(m["share_within_0.10_m"]) if "share_within_0.10_m" in m else None}
    return out


def paired_ci(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float, int]:
    draw = rng.integers(len(diff), size=(4000, len(diff)))
    lo, hi = np.quantile(np.median(diff[draw], 1), [0.05, 0.95])
    return float(np.median(diff)), float(lo), float(hi), int((diff < 0).sum())


def main() -> None:
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    nb.set_num_threads(int(os.environ.get("NUMBA_NUM_THREADS", "2")))
    store, network, basins_path, haduk_path, monthly_path = (Path(a) for a in sys.argv[1:6])
    t0 = time.time()

    d, h = np.load(basins_path), np.load(haduk_path)
    f = fetch(BRITAIN, "open", store).fields
    ids = build_only_ids(d["id"])
    real = load_monthly(monthly_path, ids)

    dry = [not c["treeless"] for c in load_manifest(store, "open")["classes"]]
    land = np.nan_to_num(f["site_fraction[class]"][..., dry]).sum(-1).ravel() > 0
    here, share = d["here"], d["km2"].astype(float)
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & land[here])
    row, col = np.divmod(here[use], f["elevation"].shape[1])
    p_all, _ = read_cells(store, BRITAIN, row, col, evaporation="warmth")
    p_all = replace(p_all, to_channel=to_channel(network, np.c_[row, col]))
    w_all = share[:, use] / share[:, use].sum(1, keepdims=True)
    e0 = Engine(p_all, ["detailed"], ["simple"], ["off"], cover="grass")
    all_ = e0.places.area.sum(-1)
    floor = (e0._base.reshape(-1, *e0.places.area.shape)[-1] > 0) & (e0.places.area > 0)
    bog_share = w_all @ (np.where(e0.boggy.reshape(-1, *e0.places.area.shape)[-1] & floor, e0.places.area, 0).sum(-1) / all_)
    plain_share = w_all @ (np.where(e0.silty.reshape(-1, *e0.places.area.shape)[-1] & floor, e0.places.area, 0).sum(-1) / all_)

    # 0. Wet blanket-bog step-size & spill_last invariance (30 wet bog cells, rain > 1800 mm)
    print("=== WET BLANKET BOG BASEFLOW SHARE INVARIANCE (30 cells, rain > 1800 mm) ===")
    bm_all = (e0.boggy.reshape(-1, *e0.places.area.shape)[-1] & floor).any(1)
    wet_idx = np.flatnonzero(bm_all & (d["pr"][use].sum(1) > 1800.0))[:30]
    pw_30, _ = read_cells(store, BRITAIN, row[wet_idx], col[wet_idx], evaporation="warmth")
    pw_30 = replace(pw_30, to_channel=to_channel(network, np.c_[row[wet_idx], col[wet_idx]]))
    tas30, pr30 = d["tas"][use[wet_idx]].astype(float), d["pr"][use[wet_idx]].astype(float)
    pet30 = makkink(tas30, f["rsds"][row[wet_idx], col[wet_idx]].astype(float), f["elevation"][row[wet_idx], col[wet_idx]].astype(float))
    air30 = {"tas": tas30[None], "pr": pr30[None], "pet": pet30[None]}
    for lbl, kw in (
        ("now_20", dict(side_passes=False)),
        ("bfi122_4", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS, steps={"detailed": 4})),
        ("bfi122_20", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS)),
        ("bfi122_20_sl", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS, spill_last=True)),
        ("bfi122_20_dh", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS, downhill=True)),
    ):
        ek = Engine(pw_30, ["detailed"], ["simple"], ["off"], cover="grass", **kw)
        eb = Engine(pw_30, ["detailed"], ["simple"], ["off"], cover="grass", **kw)
        for _ in range(10):
            ok_m = ek.year(air30, keep=True)["months"]
            eb.year(air30)
        check_residual(ek)
        check_residual(eb)
        tot = eb.sent[0].sum(1).mean()
        if "bog_slow" in ok_m:
            slow_yr = float(ok_m["bog_slow"][0].mean()) * (12 * MONTH_DAYS / SLOW_DAYS)
            print(f"  {lbl:14s} sent={tot:6.1f} mm/yr, bog_slow_out/sent={slow_yr / tot:.3f} (target {BFI:.3f}), DJF/JJA={eb.sent[0][:, [11, 0, 1]].mean():5.1f}/{eb.sent[0][:, 5:8].mean():4.1f}")
        else:
            tab_yr = float(ok_m["table"][0].mean()) * (12 * MONTH_DAYS / VALUE["recession_days"])
            print(f"  {lbl:14s} sent={tot:6.1f} mm/yr, leak_to_table/sent={tab_yr / tot:.3f}, DJF/JJA={eb.sent[0][:, [11, 0, 1]].mean():5.1f}/{eb.sent[0][:, 5:8].mean():4.1f}")

    # 1. Boggy build basins (bog > 10%, 43 basins), 20-year HadUK + Makkink PET
    bog_basins = np.flatnonzero(bog_share > BOGGY)
    cell_mask = (share[bog_basins][:, use] > 0).any(0)
    sub_use = use[cell_mask]
    sub_row, sub_col = np.divmod(here[sub_use], f["elevation"].shape[1])
    tas, pr = d["tas"][sub_use].astype(float), d["pr"][sub_use].astype(float)
    pet = makkink(tas, f["rsds"][sub_row, sub_col].astype(float), f["elevation"][sub_row, sub_col].astype(float))
    air = (tas, pr, pet)
    p, _ = read_cells(store, BRITAIN, sub_row, sub_col, evaporation="warmth")
    p = replace(p, to_channel=to_channel(network, np.c_[sub_row, sub_col]))
    w = share[bog_basins][:, sub_use]
    w = w / w.sum(1, keepdims=True)
    real_bog, bs = real[bog_basins], bog_share[bog_basins]
    sed_share = w @ np.array([rk in ROCK_WATER for rk in p.rock], float)
    idx, dtas, rpr, rpet = haduk_anomalies(h, sub_col * 1000 + 500.0, (1229 - sub_row) * 1000 + 500.0)

    configs = [
        ("now", dict(side_passes=False), 0.0, None),
        ("straight", dict(side_passes=True), 0.0, None),
        ("straight_sl", dict(side_passes=True, spill_last=True), 0.0, None),
        ("bfi_45", dict(side_passes=True, bog_baseflow=BFI), 0.0, None),
        ("bfi_90", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=90.0), 0.0, None),
        ("bfi_122", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS), 0.0, None),
        ("bfi_122_lo", dict(side_passes=True, bog_baseflow=BFI - BFI_SE, bog_baseflow_days=SLOW_DAYS), 0.0, None),
        ("bfi_122_hi", dict(side_passes=True, bog_baseflow=BFI + BFI_SE, bog_baseflow_days=SLOW_DAYS), 0.0, None),
        ("bfi_180", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=180.0), 0.0, None),
        ("dh_now", dict(side_passes=False, downhill=True), 0.0, None),
        ("dh_straight", dict(side_passes=True, downhill=True), 0.0, None),
        ("dh_bfi_122", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS, downhill=True), 0.0, None),
        ("rock_now", dict(side_passes=False, rock_table=True), 0.0, None),
        ("rock_straight", dict(side_passes=True, rock_table=True), 0.0, None),
        ("rock_bfi_45", dict(side_passes=True, bog_baseflow=BFI, rock_table=True), 0.0, None),
        ("rock_bfi_122", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS, rock_table=True), 0.0, None),
        ("rock_rec_now", dict(side_passes=False, rock_table=False), 0.0, "rec"),
        ("rock_rec_str", dict(side_passes=True, rock_table=False), 0.0, "rec"),
        ("rock_sy_now", dict(side_passes=False, rock_table=True), 0.0, "sy"),
        ("rock_sy_str", dict(side_passes=True, rock_table=True), 0.0, "sy"),
        ("pass2_now", dict(side_passes=False, passes=2.0), 0.0, None),
        ("pass2_straight", dict(side_passes=True, passes=2.0), 0.0, None),
        ("pass2_bfi_122", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS, passes=2.0), 0.0, None),
        ("leak_0.038", dict(side_passes=True, spill_last=True), 0.038, None),
        ("leak_0.16", dict(side_passes=True, spill_last=True), 0.16, None),
        ("leak_0.50", dict(side_passes=True, spill_last=True), 0.50, None),
        ("leak_1.08", dict(side_passes=True, spill_last=True), 1.08, None),
        ("leak_0.16_sf", dict(side_passes=True, spill_last=False), 0.16, None),
        ("leak_0.50_sf", dict(side_passes=True, spill_last=False), 0.50, None),
    ]
    arms = {}
    for name, kw, lk, rmode in configs:
        e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **kw)
        apply_rock_mode(e, rmode)
        if lk > 0:
            bm = e.boggy.reshape(-1, *e.places.area.shape)[-1] & (e._base.reshape(-1, *e.places.area.shape)[-1] > 0)
            e._sink = np.where(bm, lk, e._sink)
        sent = run_multiyear(e, air, idx, dtas, rpr, rpet)
        made = w @ rivers.to_year(sent, habitat.runoff(*air[1:]))
        arms[name] = made / made.mean(1, keepdims=True)

    rng = np.random.default_rng(0)
    strata = (
        ("bog > 10% (43)", bs > 0.1),
        ("10% < bog <= 30% (32)", (bs > 0.1) & (bs <= 0.3)),
        ("bog > 30% (11)", bs > 0.3),
        ("bog > 30% sedimentary (5)", (bs > 0.3) & (sed_share > 0.5)),
        ("bog > 30% igneous/metamorphic (6)", (bs > 0.3) & (sed_share <= 0.5)),
    )
    pairs = (
        ("straight", "now"),
        ("straight_sl", "straight"),
        ("bfi_45", "now"),
        ("bfi_90", "now"),
        ("bfi_122", "now"),
        ("bfi_122", "straight"),
        ("bfi_122", "bfi_45"),
        ("bfi_180", "now"),
        ("dh_bfi_122", "dh_now"),
        ("dh_straight", "straight"),
        ("rock_straight", "rock_now"),
        ("rock_bfi_122", "rock_now"),
        ("rock_bfi_122", "rock_straight"),
        ("rock_rec_str", "rock_rec_now"),
        ("rock_sy_str", "rock_sy_now"),
        ("pass2_bfi_122", "pass2_now"),
        ("leak_0.16", "straight_sl"),
        ("leak_0.50", "straight_sl"),
        ("leak_0.16_sf", "straight"),
        ("leak_0.50_sf", "straight"),
    )
    for label, q in strata:
        print(f"\n=== {label} (20-yr HadUK + Makkink PET) ===")
        print(f"{'arm':16s} {'months':>7s} {'w/s_out':>8s} {'<=1.5':>6s} {'w/s_rat':>8s} {'>real':>6s} {'late_d':>7s} {'Apr':>6s} {'Oct':>6s} {'JJA':>6s}")
        for name, v in arms.items():
            m, out, wi = miss(v[q], real_bog[q])
            ratios = swing(np.maximum(v[q], 1e-12)) / swing(real_bog[q])
            rat, hi = float(np.median(ratios)), float((ratios > 1.0).mean())
            ld = float(np.median(apart(late(v[q]), late(real_bog[q]))))
            apr = float(np.median(v[q, 3] / real_bog[q, 3]))
            oct_ = float(np.median(v[q, 9] / real_bog[q, 9]))
            jja = float(np.median(v[q, 5:8].mean(1) / real_bog[q, 5:8].mean(1)))
            print(f"{name:16s} {m:7.3f} {out:8.3f} {wi:5.0%} {rat:8.3f} {hi:5.0%} {ld:7.1f} {apr:6.2f} {oct_:6.2f} {jja:6.2f}")
        print("Paired deltas (median, 90% CI, nearer count):")
        for a, b in pairs:
            dm = np.abs(arms[a][q] - real_bog[q]).mean(1) - np.abs(arms[b][q] - real_bog[q]).mean(1)
            dws = np.log(factor(np.maximum(swing(np.maximum(arms[a][q], 1e-12)), 0), swing(real_bog[q]))) - np.log(factor(np.maximum(swing(np.maximum(arms[b][q], 1e-12)), 0), swing(real_bog[q])))
            mm, mlo, mhi, mn = paired_ci(dm, rng)
            wm, wlo, whi, wn = paired_ci(dws, rng)
            print(f"  {a:14s} - {b:13s}: months {mm:+.4f} ({mlo:+.4f}..{mhi:+.4f}, {mn}/{q.sum()}), log(w/s) {wm:+.4f} ({wlo:+.4f}..{whi:+.4f}, {wn}/{q.sum()})")

    # 2. All 195 build rivers (average year, Makkink PET) including non-boggy floodplain rivers
    print("\n=== ALL 195 BUILD RIVERS (average year, Makkink PET) ===")
    tas_a, pr_a = d["tas"][use].astype(float), d["pr"][use].astype(float)
    pet_a = makkink(tas_a, f["rsds"][row, col].astype(float), f["elevation"][row, col].astype(float))
    w_air = {"tas": tas_a[None], "pr": pr_a[None], "pet": pet_a[None]}
    plain_nonbog = (bog_share <= BOGGY) & (plain_share > 0.1)
    for name, kw in (
        ("now", dict(side_passes=False)),
        ("straight", dict(side_passes=True)),
        ("bfi_45", dict(side_passes=True, bog_baseflow=BFI)),
        ("bfi_122", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS)),
        ("rock_now", dict(side_passes=False, rock_table=True)),
        ("rock_straight", dict(side_passes=True, rock_table=True)),
        ("rock_bfi_122", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS, rock_table=True)),
    ):
        e = Engine(p_all, ["detailed"], ["simple"], ["off"], cover="grass", **kw)
        for _ in range(5):
            e.year(w_air)
        check_residual(e)
        made = w_all @ rivers.to_year(e.sent[0], habitat.runoff(pr_a, pet_a))
        made /= made.mean(1, keepdims=True)
        parts = []
        for lbl, q in (("all195", bog_share >= 0), ("rest152", bog_share <= BOGGY), (f"plain>10%({plain_nonbog.sum()})", plain_nonbog), ("bog43", bog_share > BOGGY)):
            m, out, wi = miss(made[q], real[q])
            parts.append(f"{lbl}: {m:.3f}/{out:.3f}({wi:.0%})")
        print(f"  {name:14s} " + "  ".join(parts))

    # 3. Six open British bogs (dev-panel, experiments/bogs.yaml), 20-year HadUK + Makkink PET
    print("\n=== SIX OPEN BRITISH BOGS (20-yr HadUK + Makkink PET; matched level [med for whixall, mean else] / mean-annual-lowest, m) ===")
    book = yaml.safe_load((ROOT / "experiments/bogs.yaml").read_text())
    sites = {k: s for block in ("sites", "second") for k, s in (book.get(block) or {}).items()}
    meas = parse_bogs_measured(book)
    pts = [(k, float(s["x"]), float(s["y"])) for k, s in sites.items()]
    bp, bf = read([store] * len(pts), pts, evaporation="warmth")
    depth = bp.soil_depth.copy()
    for i, (k, *_) in enumerate(pts):
        if k == "portmoak":
            depth[i] = np.where(bp.area[i] > 0, 1.5, depth[i])
        elif k == "auchencorth":
            depth[i] = np.where(bp.area[i] > 0, 1.4, depth[i])
    far = to_channel(network, np.array([(1229 - int(y // 1000), int(x // 1000)) for _, x, y in pts]))
    bp = replace(bp, bog=np.ones(len(pts), bool), soil_depth=depth, to_channel=far)
    b_tas, b_pr = np.asarray(bf["tas"], float), np.asarray(bf["pr"], float)
    b_pet = makkink(b_tas, np.asarray(bf["rsds"], float), np.asarray(bf["elevation"], float))
    b_idx, b_dtas, b_rpr, b_rpet = haduk_anomalies(h, np.array([x for _, x, _ in pts]), np.array([y for _, _, y in pts]))
    bank = np.array([hh == "riverbank" for hh in bp.habitats])
    order = [k for k, *_ in pts]
    hdr = " ".join(f"{k[:6] + ('*' if meas[k]['stat'] == 'median' else ''):>11s}" for k in order)
    print(f"{'arm':14s} {hdr}  whix_<=0.10m")
    obs_cells = []
    for k in order:
        low_s = "--" if meas[k]["low"] is None else f"{meas[k]['low']:.2f}"
        obs_cells.append(f"{meas[k]['level']:5.3f}/{low_s:>5s}")
    print(f"{'measured':14s} " + " ".join(obs_cells) + f"  {meas['whixall']['share_010']:>11.2f}")
    for name, kw, lk in (
        ("now", dict(side_passes=False), 0.0),
        ("straight", dict(side_passes=True), 0.0),
        ("straight_sl", dict(side_passes=True, spill_last=True), 0.0),
        ("bfi_45", dict(side_passes=True, bog_baseflow=BFI), 0.0),
        ("bfi_122", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS), 0.0),
        ("dh_now", dict(side_passes=False, downhill=True), 0.0),
        ("dh_bfi_122", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS, downhill=True), 0.0),
        ("leak_0.038", dict(side_passes=True, spill_last=True), 0.038),
        ("leak_0.16", dict(side_passes=True, spill_last=True), 0.16),
        ("leak_0.50", dict(side_passes=True, spill_last=True), 0.50),
        ("leak_1.08", dict(side_passes=True, spill_last=True), 1.08),
        ("leak_0.16_sf", dict(side_passes=True, spill_last=False), 0.16),
        ("leak_0.50_sf", dict(side_passes=True, spill_last=False), 0.50),
    ):
        e = Engine(bp, ["detailed"], ["simple"], ["off"], cover="grass", **kw)
        if lk > 0:
            bm = e.boggy.reshape(-1, *e.places.area.shape)[-1] & (e._base.reshape(-1, *e.places.area.shape)[-1] > 0)
            e._sink = np.where(bm, lk, e._sink)
        ds = []
        for y in range(-5, b_dtas.shape[0]):
            yi = max(y, 0)
            o = e.year({"tas": (b_tas + b_dtas[yi, :, b_idx])[None], "pr": (b_pr * b_rpr[yi, :, b_idx])[None], "pet": (b_pet * b_rpet[yi, :, b_idx])[None]}, keep=True)["months"]
            if y >= 0:
                ds.append(o["deep"][0])
        check_residual(e)
        ds = np.stack(ds)
        vals, whix_share = [], float("nan")
        for i, k in enumerate(order):
            q = (bp.area[i] > 0) & ~bank
            wh = bp.area[i, q] / bp.area[i, q].sum()
            ser = np.tensordot(ds[:, i, q, :], wh, axes=([1], [0]))
            lvl = float(np.median(ser)) if meas[k]["stat"] == "median" else float(ser.mean())
            if k == "whixall":
                whix_share = float((ser <= 0.10).mean())
            vals.append(f"{lvl:.3f}/{ser.max(1).mean():.2f}")
        print(f"{name:14s} " + " ".join(f"{v:>11s}" for v in vals) + f"  {whix_share:>11.2f}")

    # 4. Riverbanks in peat country (1,000 mapped peat squares, average year)
    print("\n=== RIVERBANKS IN PEAT COUNTRY (1,000 mapped peat squares, avg year) ===")
    ok = (np.nan_to_num(f["site_fraction[class]"])[..., 1:].sum(-1) > 0.9) & np.isfinite(f["pr"]).all(-1) & np.isfinite(f["rsds"]).all(-1)
    peat = f["superficial_class"] == SUPERFICIAL.index("peat")
    rr, cc = np.nonzero(ok & peat)
    pick = np.random.default_rng(7).choice(len(rr), min(1000, len(rr)), replace=False)
    pp, pg = read_cells(store, BRITAIN, rr[pick], cc[pick], evaporation="warmth")
    pp = replace(pp, to_channel=to_channel(network, np.c_[rr[pick], cc[pick]]))
    pw = {
        "tas": np.asarray(pg["tas"], float)[None],
        "pr": np.asarray(pg["pr"], float)[None],
        "pet": makkink(np.asarray(pg["tas"], float), np.asarray(pg["rsds"], float), np.asarray(pg["elevation"], float))[None],
    }
    h_bank = pp.habitats.index("riverbank")
    for name, tbl, kw in (
        ("now_simple", "simple", dict(side_passes=False)),
        ("straight_simple", "simple", dict(side_passes=True)),
        ("bfi45_simple", "simple", dict(side_passes=True, bog_baseflow=BFI)),
        ("bfi122_simple", "simple", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS)),
        ("now_river", "river", dict(side_passes=False)),
        ("straight_river", "river", dict(side_passes=True)),
        ("bfi122_river", "river", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS)),
        ("bfi122_dh", "simple", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS, downhill=True)),
    ):
        e = Engine(pp, ["detailed"], [tbl], ["off"], cover="grass", **kw)
        for _ in range(10):
            out = e.year(pw, keep=True)["months"]
        check_residual(e)
        fl = (e._base.reshape(-1, *pp.area.shape)[-1] > 0) & (pp.area > 0)
        q = fl.any(1) & (pp.area[:, h_bank] > 0)
        d_b, tab = out["deep"][0][q, h_bank], out["table"][0][q]
        bslow = out["bog_slow"][0][q] if "bog_slow" in out else np.zeros_like(tab)
        print(f"  {name:16s} bank W/S {np.median(d_b[:, [11,0,1]].mean(1)):.3f}/{np.median(d_b[:, 5:8].mean(1)):.3f} m; table Jan/Jul {np.median(tab[:, 0]):5.1f}/{np.median(tab[:, 6]):4.1f} mm; bog_slow Jan/Jul {np.median(bslow[:, 0]):5.1f}/{np.median(bslow[:, 6]):4.1f} mm")

    # 5. MapGround(bog_water=True) on the Lake District 10x10 km shared box + save/resume check
    print("\n=== MAPGROUND(bog_water=True) LAKE DISTRICT 10x10 km BOX ===")
    mg = {}
    for name, kw in (
        ("now", {}),
        ("straight", dict(side_passes=True)),
        ("bfi_45", dict(side_passes=True, bog_baseflow=BFI)),
        ("bfi_122", dict(side_passes=True, bog_baseflow=BFI, bog_baseflow_days=SLOW_DAYS)),
    ):
        g = MapGround(store, LAKES, rivers=network, evaporation="warmth", **kw)
        for y in range(4):
            out = g.forcing(range(y, y + 1))
        eng_r = check_residual(g.engine)
        mire_r = check_residual(g.mire) if g.mire is not None else 0.0
        sent_m = g.mire.sent[0].mean(0) if g.mire is not None else np.zeros(12)
        mg[name] = (out, sent_m, eng_r, mire_r)
        print(f"  {name:10s} n_bogs={len(g.bogs)} res=({eng_r:.2e}, {mire_r:.2e}) mire Apr={sent_m[3]:.1f} Jun={sent_m[5]:.1f} Aug={sent_m[7]:.1f} Oct={sent_m[9]:.1f} JJA={sent_m[5:8].mean():.1f} DJF={sent_m[[11,0,1]].mean():.1f}")
        if name == "bfi_122":
            with tempfile.TemporaryDirectory() as td:
                mem = Path(td) / "lakes.npz"
                g.save(mem, 4)
                out_cont = g.forcing(range(4, 5))
                g2 = MapGround.again(g.settings(), store=store, rivers=network)
                g2.load(mem)
                out_res = g2.forcing(range(4, 5))
                max_diff = max(float(np.nanmax(np.abs(out_cont[k] - out_res[k]))) for k in ("water_depth", "wetness", "aet_pet_tm"))
                mire_diff = float(np.max(np.abs(g.mire.sent - g2.mire.sent)))
                print(f"  save/resume check on bfi_122: max forcing diff={max_diff:.2e}, mire sent diff={mire_diff:.2e}")
                if max_diff > 0.0 or mire_diff > 0.0:
                    raise ValueError(f"save/resume mismatch: {max_diff}, {mire_diff}")
    for nm in ("straight", "bfi_45", "bfi_122"):
        d_wd = float(np.nanmax(np.abs(mg[nm][0]["water_depth"] - mg["now"][0]["water_depth"])))
        d_wet = float(np.nanmax(np.abs(mg[nm][0]["wetness"] - mg["now"][0]["wetness"])))
        d_aet = float(np.nanmax(np.abs(mg[nm][0]["aet_pet_tm"] - mg["now"][0]["aet_pet_tm"])))
        print(f"  {nm:10s} - now max abs diff across Lakes habitats: water_depth={d_wd:.4f} m, wetness={d_wet:.4f}, aet_pet_tm={d_aet:.4f}")

    # 6. Tight mineral hillslopes (clay_loam vs Svartberget 6 m/day till; side_passes x downhill)
    print("\n=== TIGHT MINERAL HILLSLOPES (clay_loam vs 6.0 m/day till, side_passes x downhill) ===")
    one3 = np.ones((1, 3))
    hill_yr = {
        "tas": np.full((1, 1, 12), 8.0),
        "pr": np.array([[[150, 130, 110, 80, 70, 60, 65, 80, 100, 130, 150, 160.0]]]),
        "pet": np.array([[[10, 15, 30, 50, 75, 85, 85, 70, 45, 25, 12, 8.0]]]),
    }
    for label, slab_k in (("clay_loam_0.048", None), ("till_6.0", np.full((1, 3), 6.0))):
        pt = Places(["p"], ["upper_slope", "mid_slope", "lower_slope"], one3 / 3, np.array([[0.8, 1.0, 1.2]]), np.array([[20.0, 10.0, 2.0]]), 0 * one3, np.array([["clay_loam", "clay_loam", "clay_loam"]]), tight=np.ones((1, 3), bool), to_channel=np.array([300.0]), slope=np.array([[0.08, 0.06, 0.03]]), slab_k=slab_k)
        for dh in (False, True):
            for sp in (False, True):
                e = Engine(pt, ["detailed"], ["simple"], ["off"], cover="grass", downhill=dh, side_passes=sp)
                for _ in range(5):
                    e.year(hill_yr)
                check_residual(e)
                s = e.sent[0, 0]
                print(f"  {label:16s} dh={str(dh):5s} sp={str(sp):5s}: DJF={s[[11,0,1]].mean():5.1f} JJA={s[5:8].mean():4.1f} w/s={s[[11,0,1]].mean() / max(s[5:8].mean(), 1e-9):6.2f} tab_end={e.state['table'].item():5.1f} mm")

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
