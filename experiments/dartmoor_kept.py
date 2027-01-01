"""How peat thins with slope on Dartmoor: wold's frozen draws beside the 272 depths kept (dartmoor_kept.yaml). `read` is run once, by hillwater, on a commit that has been read by another.

uv run --with scikit-learn python experiments/dartmoor_kept.py try                                   made-up points
uv run --with scikit-learn python experiments/dartmoor_kept.py plan BUILD                            the error to expect and the pass mark, from the 128 open points
uv run --with scikit-learn python experiments/dartmoor_kept.py wold PREPARED LAST NAME...            each draw's shape, kept in LAST/shape-NAME.npz; no point is read
uv run --with scikit-learn python experiments/dartmoor_kept.py read LAST BUILD KEPT FROZEN NAME...   the one look. FROZEN is the commit that was read, NAMEs those in dartmoor_kept.yaml there"""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import slope_under as su

AGAIN, POINTS, FLAT = 4000, 272, 0.05
LIMIT = 0.55  # root mean square miss of the three logs
MINE = tuple(f"experiments/{v}" for v in ("dartmoor_kept.py", "dartmoor_kept.yaml", "slope_under.py"))
BINS = ("3 to 5", "5 to 7", "7 to 10")


def points(path):
    """Depth, cm; slope, degrees; and the 1 km square."""
    r = list(csv.DictReader(open(path)))
    d, s, e, n = (np.array([float(x[c]) for x in r]) for c in ("depth", "Slope_5m", "easting", "northing"))
    return d, s, (e // 1000).astype(int) * 10000 + (n // 1000).astype(int)


def again(d, s, square, rng, many=AGAIN, squares=None):
    """The shape with whole squares drawn again."""
    names, of = np.unique(square, return_inverse=True)
    rows = [np.flatnonzero(of == j) for j in range(len(names))]
    with np.errstate(all="ignore"):
        return np.array([su.shape(d, s, np.concatenate([rows[j] for j in rng.integers(len(rows), size=squares or len(rows))])) for _ in range(many)])


def judge(mine, d, s, square, rng):
    """Passes if the shape lies within LIMIT of the points', and lies nearer them than one depth for all slopes does in 95 of 100 redraws of squares."""
    real, redraws = su.shape(d, s), again(d, s, square, rng)
    redraws = redraws[np.isfinite(redraws).all(1)]
    far, flat = su.off(mine, real), su.off(0, real)
    worse = (su.off(mine, redraws) >= su.off(0, redraws)).mean()
    return bool(far <= LIMIT and worse <= FLAT), far, flat, worse, real, np.quantile(redraws, (0.05, 0.95), 0)


def made(rng, shape, squares=24, each=11, size=90.0):
    """Points on made-up squares: middle depth by slope as `shape`, scatter between squares and between points."""
    n = squares * each
    square, slope = np.repeat(np.arange(squares), each), rng.gamma(2.5, 2.1, n)
    level = np.r_[0.0, shape][np.digitize(slope, (3, 5, 7))]
    return size * np.exp(level + rng.normal(0, 0.35, squares)[square] + rng.normal(0, 0.6, n)), slope, square


def attempt():
    rng, real = np.random.default_rng(1), np.log((0.48, 0.28, 0.16))
    cases = {"as steep as the open points, wold right": (real, real), "one depth for all, wold as the open points": (np.zeros(3), real), "half the thinning in the log, wold as the open points": (real / 2, real), "the sign right and the size wrong": (real, real / 5), "thicker on slopes": (-real, real)}
    global AGAIN
    AGAIN, kept = 300, AGAIN
    for text, (truth, mine) in cases.items():
        print(f"  {text}: passes {100 * np.mean([judge(mine, *made(rng, truth), rng)[0] for _ in range(100)]):.0f} %")
    AGAIN = kept
    a = judge(real, *made(rng, real), rng)
    b = judge(real, *(lambda d, s, q: (3 * d, s, q))(*made(np.random.default_rng(5), real)), np.random.default_rng(6))
    c = judge(real, *made(np.random.default_rng(5), real), np.random.default_rng(6))
    assert np.isclose(b[1], c[1]) and b[0] == c[0], "the middle depth of all points must count for nothing"
    assert a[4].shape == (3,)
    print("  three times the peat everywhere changes nothing")


def plan(build):
    d, s, square = points(build)
    rng, real = np.random.default_rng(2), su.shape(d, s)
    few = again(d, s, square, rng, squares=24)
    few = few[np.isfinite(few).all(1)]
    e = su.off(few, real)
    print(f"  the open points, {len(d)} in {len(np.unique(square))} squares: " + ", ".join(f"{b} degrees {np.exp(v):.2f}" for b, v in zip(BINS, real, strict=True)) + f" of the depth at 0 to 3; one depth for all is off by {su.off(0, real):.2f}")
    print(f"  were the open shape true, 24 squares would miss it by {np.median(e):.2f} (95 % {np.quantile(e, 0.95):.2f})")
    for text, mine in {"the open points' shape": real, "half of it in the log": real / 2, "a fifth": real / 5}.items():
        ok = nul = 0
        names, of = np.unique(square, return_inverse=True)
        for _ in range(200):
            pick = rng.integers(len(names), size=24)
            rows = np.concatenate([np.flatnonzero(of == j) for j in pick])
            tag = np.concatenate([np.full((of == j).sum(), n) for n, j in enumerate(pick)])
            ok += judge_few(mine, d[rows], s[rows], tag, rng)
            nul += judge_few(mine, d[rng.permutation(rows)], s[rows], tag, rng)
        print(f"  a wold with {text} passes {ok / 2:.0f} % if the open points are the truth, {nul / 2:.0f} % if depth and slope are not linked")


def judge_few(mine, d, s, tag, rng):
    real, redraws = su.shape(d, s), again(d, s, tag, rng, 300)
    redraws = redraws[np.isfinite(redraws).all(1)]
    return su.off(mine, real) <= LIMIT and (su.off(mine, redraws) >= su.off(0, redraws)).mean() <= FLAT


def wold(ground, last, *names):
    from wold.history import peat

    g = np.load(ground)
    P, Y, deg = (g["pr"] - g["sun"]).sum(1), g["tas"].mean(1), np.degrees(np.arctan(g["slope"]))
    ok = (g["sampled"] & (P > 900) & (P < 1700) & (Y > 7) & (Y < 9))[:, None] & g["there"]
    for name in names:
        v = []
        for seed in range(3):
            deep = np.load(Path(last) / f"full-{name}-{seed}.npz")["deep"]
            q = ok & (deep >= peat.BOG_M)
            v.append(su.shape(deep[q], deg[q]))
        np.savez(Path(last) / f"shape-{name}.npz", shape=np.mean(v, 0), seeds=v)
        print(f"  {name}: " + ", ".join(f"{b} degrees {np.exp(m):.2f} ({np.exp(min(c)):.2f} to {np.exp(max(c)):.2f})" for b, m, c in zip(BINS, np.mean(v, 0), np.array(v).T, strict=True)))


def read(last, build, kept, frozen, *names):
    import yaml

    done = Path(last) / "dartmoor-read.txt"
    if done.exists():
        raise SystemExit("the points have been read: one look was given")
    held = [subprocess.run(["git", "show", f"{frozen}:{v}"], capture_output=True) for v in MINE]
    pushed = subprocess.run(["git", "branch", "-r", "--contains", frozen], capture_output=True, text=True).stdout
    if len(frozen) < 7 or "origin/" not in pushed or any(h.returncode or h.stdout != Path(v).read_bytes() for h, v in zip(held, MINE, strict=True)):
        raise SystemExit("the scripts or the rule are not as they were at the pushed commit that was read")
    told = yaml.safe_load(Path(MINE[1]).read_text())["frozen draws"] or {}
    if not names or set(names) != set(told):
        raise SystemExit("not the draws that were frozen")
    shape = {k: np.load(Path(last) / f"shape-{k}.npz")["shape"] for k in names}
    if any(not np.allclose(np.exp(shape[k]), told[k], atol=0.006) for k in names):
        raise SystemExit("a draw's shape is not the one that was frozen")
    done.write_text(f"opened on {frozen}\n")  # before the points, so that a run that breaks has still used the look
    d, s, square = points(kept)
    if len(d) != POINTS or np.isin(square, points(build)[2]).any():
        raise SystemExit("not the kept points")
    out = []
    for k in names:
        ok, far, flat, worse, real, ends = judge(shape[k], d, s, square, np.random.default_rng(3))
        out.append(f"{k}: {'PASSES' if ok else 'FAILS'}. Off by {far:.2f} (limit {LIMIT}); one depth for all {flat:.2f}, and as near or nearer in {100 * worse:.1f} % of redraws (limit {100 * FLAT:.0f})")
    out.append("the points: " + ", ".join(f"{b} degrees {np.exp(m):.2f} ({np.exp(lo):.2f} to {np.exp(hi):.2f})" for b, m, lo, hi in zip(BINS, real, *ends, strict=True)) + " of the middle depth at 0 to 3")
    with open(done, "a") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"try": attempt, "plan": plan, "wold": wold, "read": read}[sys.argv[1]](*sys.argv[2:])
