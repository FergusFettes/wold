"""National peat runs answered on a sample of the build squares (peat_sample.yaml). Peat on one square does not touch the next, so a sample gives back the nation's answer for a fraction of the work.

uv run python experiments/peat_sample.py test STORE RUN.npz OTHER.npz [MORE.npz ...]     three ways of drawing, against finished national runs
uv run python experiments/peat_sample.py pick RUN.npz STORE     the squares, once, into peat_sample.npz; every arm uses the same
uv run python experiments/peat_sample.py run IN.npz OUT.npz PROCESSES RULES     the sample alone; RULES as in wold peat run
uv run python experiments/peat_sample.py beside NATION.npz NAME=SAMPLE.npz ...     what each arm changes from the nation's run on the same squares, with a range"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wold.history.guard import BRITAIN
from wold.history.nation import one
from wold.history.peat import BOG_M, RULES, START
from wold.store import fetch
from pathlib import Path

SIDE, IN, SEED, DRAWS = 50, 12, 0, 500  # km a side of the blocks drawn again for the range; one square in so many
STEPS = 20  # a month
AGES = (9000, 7000, 0)
HILL_M = 200
PICKED = Path(__file__).with_suffix(".npz")


def built(at) -> np.ndarray:
    """The build squares of the peat map's split: no measured value is read here."""
    return np.flatnonzero(np.load(Path(__file__).parents[1] / "checks/data/peat_map.npz")["part"][at[:, 0], at[:, 1]] == 1)


def block(at, side) -> np.ndarray:
    return np.unique((at[:, 0] // side) * 10_000 + at[:, 1] // side, return_inverse=True)[1]


def draw(at, way: str = "squares", one_in: int = IN, seed: int = SEED) -> np.ndarray:
    """Build squares, sorted. "squares": within every 50 km block one in `one_in`, by lot. "tens", "fifties": whole 10 or 50 km squares, one in `one_in`."""
    s, rng = built(at), np.random.default_rng(seed)
    if way == "squares":
        order = np.lexsort((rng.random(len(s)), block(at[s], SIDE)))
        return np.sort(s[order[rng.integers(one_in) :: one_in]])
    b = block(at[s], {"tens": 10, "fifties": 50}[way])
    return np.sort(s[np.isin(b, rng.permutation(b.max() + 1)[: round((b.max() + 1) / one_in)])])


def layer(z, age: int) -> np.ndarray:
    return z["bog"][START // 100 - 1 - age // 100, 0] / 100


def told(old, new, hill) -> dict:
    """What one run says beside another on the same squares. Both are dicts of depths by age, m; `hill` marks squares on high ground."""
    was, now = old[0] >= BOG_M, new[0] >= BOG_M
    share = {f"bogs at {a:,}, points": 100 * (np.mean(new[a] >= BOG_M) - np.mean(old[a] >= BOG_M)) for a in AGES}
    return share | {"alike, %": 100 * np.mean(was == now), "middle depth, m": np.median(new[0][now]) - np.median(old[0][was]),
                    "on hills, m": np.median(new[0][now & hill]) - np.median(old[0][was & hill]), "all bog peat, %": 100 * (np.sum(new[0] * now) / np.sum(old[0] * was) - 1)}


def spread(old, new, hill, blocks, seed=1) -> dict:
    """The ends of nine in ten of `told`, whole blocks drawn again."""
    rows = [np.flatnonzero(blocks == b) for b in range(blocks.max() + 1)]
    rng, got = np.random.default_rng(seed), []
    for _ in range(DRAWS):
        i = np.concatenate([rows[b] for b in rng.integers(len(rows), size=len(rows))])
        got.append(list(told({a: v[i] for a, v in old.items()}, {a: v[i] for a, v in new.items()}, hill[i]).values()))
    return dict(zip(told(old, new, hill), np.percentile(got, [5, 95], axis=0).T, strict=True))


def high(at, store: str) -> np.ndarray:
    return fetch(BRITAIN, "open", store).fields["elevation"][at[:, 0], at[:, 1]] >= HILL_M


def pick(run: str, store: str) -> None:
    at = np.load(run)["at"]
    s = draw(at)
    np.savez_compressed(PICKED, square=s, at=at[s], hill=high(at[s], store))
    print(f"{len(s):,} squares, {high(at[s], store).mean():.0%} on hills, in {block(at[s], SIDE).max() + 1} blocks")


def test(store: str, first: str, *others: str) -> None:
    z = np.load(first)
    at, old = z["at"], {a: layer(z, a) for a in AGES}
    s, hill = built(at), high(at, store)
    for path in others:
        y = np.load(path)
        new = {a: layer(y, a) for a in AGES}
        cut = lambda r, i: {a: v[i] for a, v in r.items()}  # noqa: E731
        truth = told(old, new, hill)
        print(path.split("/")[-1], "| all Britain", {k: round(float(v), 2) for k, v in truth.items()}, "| build", {k: round(float(v), 2) for k, v in told(cut(old, s), cut(new, s), hill[s]).items()})
        for way in ("squares", "tens", "fifties"):
            for one_in in (12, 24) if way == "squares" else (12,):
                picks = [draw(at, way, one_in, seed) for seed in range(100)]
                off = np.array([[v - t for v, t in zip(told(cut(old, i), cut(new, i), hill[i]).values(), truth.values(), strict=True)] for i in picks])
                print(f"  {way}, one in {one_in}: {np.mean([len(i) for i in picks]):,.0f} squares; nine in ten draws within", dict(zip(truth, np.percentile(np.abs(off), 90, axis=0).round(2).tolist(), strict=True)))


def run(path: str, out: str, processes: str, rules: str) -> None:
    use, t = RULES[rules] if rules in RULES else RULES["plain"] | json.loads(rules), time.time()
    k = np.load(PICKED)
    s = k["square"]
    assert (np.load(path)["at"][s] == k["at"]).all()
    parts = np.array_split(np.random.default_rng(0).permutation(len(s)), 4 * int(processes))
    bog, fen = (np.zeros((START // 100, 1, len(s)), "f4") for _ in range(2))
    with ProcessPoolExecutor(int(processes)) as pool:
        for i, (_, b, f, lost) in zip(parts, pool.map(one, [(path, np.sort(s[i]), STEPS, 1, use) for i in parts]), strict=True):
            assert lost < 1e-6
            bog[..., np.sort(i)], fen[..., np.sort(i)] = b, f
    np.savez_compressed(out, at=k["at"], square=s, rules=json.dumps(use), age=np.arange(START - 100, -1, -100), bog=np.round(bog * 100).astype("u2"), fen=np.round(fen * 100).astype("u2"))
    print(f"{len(s):,} squares in {time.time() - t:.0f} s")


def beside(nation: str, *arms: str) -> None:
    z, hill = np.load(nation), np.load(PICKED)["hill"]
    for arm in arms:
        name, path = arm.split("=")
        y = np.load(path)
        assert (z["at"][y["square"]] == y["at"]).all()
        old, new = {a: layer(z, a)[y["square"]] for a in AGES}, {a: layer(y, a) for a in AGES}
        ends = spread(old, new, hill, block(y["at"], SIDE))
        print(f"{name}: {len(y['at']):,} squares; bogs {np.mean(new[0] >= BOG_M):.1%} for {np.mean(old[0] >= BOG_M):.1%}, middle depth {np.median(new[0][new[0] >= BOG_M]):.2f} for {np.median(old[0][old[0] >= BOG_M]):.2f} m")
        for k, v in told(old, new, hill).items():
            print(f"  {k}: {v:+.2f}, {ends[k][0]:+.2f} to {ends[k][1]:+.2f}")


if __name__ == "__main__":
    {"test": test, "pick": pick, "run": run, "beside": beside}[sys.argv[1]](*sys.argv[2:])
