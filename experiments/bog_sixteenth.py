"""One square in sixteen of the working bogs: which squares, whether those grown before came out the same, and the file for map runs (bog_sixteenth.yaml).

uv run python experiments/bog_sixteenth.py squares IN.npz READY_BEFORE.npz SHARED.npz ALL.npz
uv run python experiments/bog_sixteenth.py same GROWN.npz READY.npz GROWN_BEFORE.npz READY_BEFORE.npz   (rc 1 at any difference)
uv run python experiments/bog_sixteenth.py pack IN.npz GROWN.npz READY.npz NATION.npz SQUARES.npz OUT.npz  (as history.grown.Grown.read takes it)
uv run python experiments/bog_sixteenth.py judge STORE IN.npz NATION.npz OUT.npz READY_BEFORE.npz    (building squares of Scotland; WOLD_RAW_PATH set)"""

import subprocess
import sys

import numpy as np

EVERY = 4


def place(at) -> np.ndarray:
    return at[:, 0].astype(int) * 10_000 + at[:, 1]


def squares(path, before, shared, out):
    at = np.load(path)["at"]
    s = np.flatnonzero((at % EVERY == EVERY // 2).all(1))
    old = s[np.isin(place(at[s]), place(np.load(before)["at"]))]
    np.savez(out, square=s)
    np.savez(shared, square=old)
    print(f"{len(s):,} squares, {len(old)} grown before")


def same(grown, ready, grown_before, before):
    """Each grown file is in the order of its ready file; squares are told by their row and column."""
    mine, old = place(np.load(ready)["at"]), place(np.load(before)["at"])
    _, i, j = np.intersect1d(mine, old, return_indices=True)
    gap = np.abs(np.load(grown)["bog"][:, i] - np.load(grown_before)["bog"][:, j])
    print(f"{len(i)} squares grown before: {(gap > 0).sum()} of {gap.size:,} depths differ, the most by {gap.max():.2e} m")
    sys.exit(int(gap.max() > 0))


def pack(path, grown, ready, nation, where, out):
    import bog_file

    s = np.load(where)["square"]
    with np.load(path) as z, np.load(nation) as n, np.load(grown) as g, np.load(ready) as k:
        assert np.array_equal(z["at"], n["at"]) and np.array_equal(k["at"], z["at"][s])
        commit = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True).stdout.strip()
        np.savez_compressed(out, at=z["at"][s], age=n["age"], bog=g["bog"], fen=n["fen"][:, 0][:, s], way=k["b_way"], tan=k["b_tan"], evaporation=str(z["evaporation"]) if "evaporation" in z else "warmth", label=bog_file.LABEL, rules=bog_file.RULES, read=bog_file.READ, wold=commit, parts="the usual store's fifths")
        for t in (9000, 7000, 6000, 3000, 0):
            i = int(np.argmin(np.abs(n["age"] - t)))
            print(f"{t:5d} years ago: bog on {(g['bog'][i] >= 0.1).mean():.1%} of ground, whole squares {(n['bog'][i, 0][s] >= 10).mean():.1%}")


def judge(store, path, nation, out, before):
    from peat_missed import scottish_soils
    from peaty_tops import DATA, ahead, drained

    from wold.history.guard import BRITAIN
    from wold.sources import Raw
    from wold.store import fetch

    soil, f = scottish_soils(Raw.default(download=False)), fetch(BRITAIN, "open", store).fields
    with np.load(path) as z, np.load(nation) as n, np.load(out) as g, np.load(before) as b:
        s = np.flatnonzero((z["at"] % EVERY == EVERY // 2).all(1))
        r, c = g["at"].T
        whole, deep, fresh = n["bog"][-1, 0][s] / 100.0, g["bog"][-1], ~np.isin(place(g["at"]), place(b["at"]))
    on = fresh & (np.load(DATA / "peat_map.npz")["part"][r, c] == 1) & np.isfinite(soil["peat"][r, c])
    r, c, whole, deep = r[on], c[on], whole[on], deep[on]
    water, block = drained(f["pr"][r, c], f["pet"][r, c]), r // 50 * 100 + c // 50
    of, rng = [np.flatnonzero(block == b) for b in np.unique(block)], np.random.default_rng(0)
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(1000)]
    print(f"{on.sum()} fresh building squares of Scotland, {len(of)} blocks")
    for what, least, seen in (("deep peat", 0.5, soil["peat"][r, c]), ("peat and peaty tops, from 0.1 m", 0.1, (soil["peat"] + soil["peaty top"])[r, c])):
        v, w, half = (deep >= least).mean(1), (whole >= least).astype(float), seen >= 0.5
        lead = [ahead(v[j], half[j]) - ahead(water[j], half[j]) for j in draws]
        print(f"  {what}: map {seen.mean():.2f} of the ground, parts {v.mean():.2f}, whole squares {w.mean():.2f}; miss a square {np.abs(v - seen).mean():.3f}, {np.abs(w - seen).mean():.3f}; "
              f"rank {ahead(v, half):.3f}, water {ahead(water, half):.3f}, whole {ahead(w, half):.3f}; lead over water {np.mean(lead):+.3f} ({np.quantile(lead, 0.05):+.3f} to {np.quantile(lead, 0.95):+.3f})")


if __name__ == "__main__":
    {"squares": squares, "same": same, "pack": pack, "judge": judge}[sys.argv[1]](*sys.argv[2:])
