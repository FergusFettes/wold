"""The usual air of the past against the finer model's dates alone, on records that are not pollen (finer_air.yaml).

uv run python experiments/finer_air.py STORE TEMP12K_FOLDER [AIR]     seconds; WOLD_RAW_PATH set. AIR: another of climate.MODELS in place of the finer (raw_air.yaml)"""

import sys
from pathlib import Path

import numpy as np
import yaml

from wold import fetch
from wold.history.climate import Past
from wold.history.guard import BRITAIN

AIRS = ("hadcm3", "hadcm3_fine")
LAKES = {"Lochnagar28.Dalton.2005": (325200, 785800), "Lochnagar30.Dalton.2005": (325200, 785800), "TalkinTarn.Langdon.2004": (354500, 558900), "BiglandTarn.Barber.2013": (335500, 482700)}


def read(path: Path) -> np.ndarray:
    """Age BP and July, C, of each sample since 11,700 BP."""
    rows = [v.split("\t") for v in path.read_text(errors="replace").splitlines() if v and v[0] != "#"]
    a, t = (rows[0].index(next(c for c in rows[0] if c.startswith(k))) for k in ("age", "temperature"))
    v = np.array([(float(q[a]), float(q[t])) for q in rows[1:] if q[a] and q[t]])
    return v[(v[:, 0] < 11_700) & (np.abs(v[:, 1]) < 100)]


def main(store: str, folder: str, other: str = AIRS[1]) -> None:
    f, early = fetch(BRITAIN, "open", store).fields, yaml.safe_load(Path(__file__).with_name("early_air.yaml").read_text())["records"]

    def past(at):
        r, c = 1229 - at[1] // 1000, at[0] // 1000
        now = {k: f[k][[r], [c]].astype(float) for k in ("tas", "pr", "pet")}
        air = [Past(now, np.array([float(at[0])]), np.array([float(at[1])]), model=m) for m in (AIRS[0], other)]
        return lambda what, ages: np.array([[what({k: np.asarray(v)[0] for k, v in p.at(max(a, 0)).items()}) for a in ages] for p in air])

    july, year = (lambda v: v["tas"].max()), (lambda v: v["tas"].mean())
    spare = lambda v: (v["pr"] - v["pet"]).sum()  # noqa: E731
    warm = {}
    for name, at in LAKES.items():
        rows = read(Path(folder) / f"{name}.txt")
        warm.setdefault(name.split(".")[0].rstrip("0123456789"), []).append((rows[:, 0], rows[:, 1], past(at)(july, rows[:, 0])))
    k = early["Hawes Water"]
    warm["Hawes Water"] = [(np.array(k["BP"]), np.array(k["C"]), past(k["at"])(july, k["BP"]))]
    k = early["Wateringbury"]
    warm["Wateringbury, the year"] = [(np.array(k["BP"]), np.array(k["C from 9000 BP"]), past(k["at"])(year, k["BP"]))]
    rng = np.random.default_rng(0)
    for name, parts in warm.items():
        d, core = np.concatenate([p[2] - p[1] for p in parts], 1), np.repeat(np.arange(len(parts)), [len(p[1]) for p in parts])

        def off(i, d=d, core=core):
            """Each core from its own mean."""
            v, k = d[:, i], core[i]
            for j in np.unique(k):
                v[:, k == j] -= v[:, k == j].mean(1, keepdims=True)
            return np.sqrt((v**2).mean(1))

        n = len(core)
        a = off(np.arange(n))
        more = [np.diff(off(rng.integers(n, size=n)))[0] for _ in range(1000)]
        print(f"{name:24s} {n:3d} samples: usual {a[0]:.2f} C, other {a[1]:.2f}; other less usual {a[1] - a[0]:+.2f} ({np.quantile(more, 0.05):+.2f} to {np.quantile(more, 0.95):+.2f})")
    k = early["Folkestone"]
    for what, pick in (("warmest", np.max), ("coldest", np.min)):
        got, (low, high) = past(k["at"])(lambda v, pick=pick: pick(v["tas"]), k["BP"]), np.array(k[what]).T
        print(f"Folkestone, {what}: inside the beetles' range, usual and other", ((got >= low) & (got <= high)).sum(1), "of", len(low), got.round(1).tolist())
    for name, at, first, last in (("Kent", early["Wateringbury"]["at"], 11_000, 8000), ("Hawes Water", early["Hawes Water"]["at"], 10_000, 6000)):
        ages = np.arange(last, first + 1, 500)
        got, now, wetter = past(at)(spare, ages), past(at)(spare, [0]), past(at)(spare, [8000, 7500])
        print(f"{name}, dry {first} to {last} BP: drier than 0 BP at, usual and other", (got < now).sum(1), "of", len(ages), "; from 8,000 to 7,500 BP", np.diff(wetter)[:, 0].round(), "mm")


if __name__ == "__main__":
    main(*sys.argv[1:])
