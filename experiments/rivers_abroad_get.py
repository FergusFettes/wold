"""Takes build basins, by name, out of the packs of CAMELS-DE and CAMELS-DK (experiments/rivers_abroad.yaml). Nothing else is unpacked or written.

uv run python experiments/rivers_abroad_get.py weather SPLIT.csv     # rain, warmth, damp and light by month. The flow beside them in the same files is dropped and never written
uv run python experiments/rivers_abroad_get.py flow SPLIT.csv --go   # flow by month. Only after hillwater's GO
"""

import csv
import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

TO = Path(__file__).parents[1] / "data/raw/rivers-abroad"
PACKS = {
    "CAMELS-DE": dict(url="https://zenodo.org/api/records/13837553/files/camels_de.zip/content", name="timeseries/CAMELS_DE_hydromet_timeseries_{}.csv", flow=["discharge_spec_obs"],
                      weather=["precipitation_mean", "temperature_min", "temperature_mean", "temperature_max", "humidity_mean", "radiation_global_mean"]),
    "CAMELS-DK": dict(url="https://dataverse.geus.dk/api/access/datafile/83022", name="Gauged_catchments/CAMELS_DK_obs_based_{}.csv", flow=["Qobs"], weather=["precipitation", "temperature", "pet"]),
}
DAY = ("date", "time")  # what the packs may call their first column


class Far(io.RawIOBase):
    """A file on a server, read by byte ranges, so that a pack is never fetched whole."""

    def __init__(self, url: str):
        self.url, self.at = url, 0
        self.size = int(self._ask(0, 0).headers["Content-Range"].split("/")[1])

    def _ask(self, a: int, b: int):
        for k in range(8):
            r = requests.get(self.url, headers={"User-Agent": "python", "Range": f"bytes={a}-{b}"}, timeout=120)
            if r.status_code not in (429, 502, 503, 504):
                break
            wait = r.headers.get("Retry-After", "")
            time.sleep(min(int(wait) if wait.isdigit() else 15 * 2**k, 600))
        r.raise_for_status()
        if r.status_code != 206:
            raise ValueError("the server does not give parts of a file")
        return r

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, into):
        if self.at >= self.size or not len(into):
            return 0
        got = self._ask(self.at, min(self.at + len(into), self.size) - 1).content
        into[: len(got)] = got
        self.at += len(got)
        return len(got)


def build(split: Path, pack: str) -> set[str]:
    """The basins of a pack that may be opened: dealt to build and marked for use."""
    with open(split, newline="") as f:
        return {r["gauge_id"] for r in csv.DictReader(f) if (r["set"], r["part"], r["use"]) == (pack, "build", "yes")}


def months(lines, want: list[str]) -> dict[str, list]:
    """The mean of the wanted columns by month and the days that have them all, from daily lines. Every other column is dropped as the line is read."""
    rows = csv.reader(lines)
    head = next(rows)
    if missing := [c for c in want if c not in head] or (head[0] not in DAY and ["a day"]):
        raise ValueError(f"no column {missing}; the file names {head}")
    at, out = [head.index(c) for c in want], {}
    for row in rows:
        v = [row[i] for i in at]
        if all(x not in ("", "NA", "nan", "NaN") for x in v):
            m = out.setdefault(row[0][:7], [0] + [0.0] * len(want))
            m[0] += 1
            for i, x in enumerate(v, 1):
                m[i] += float(x)
    return {k: [m[0], *(x / m[0] for x in m[1:])] for k, m in sorted(out.items())}


def take(z: zipfile.ZipFile, pack: str, kind: str, ids, split: Path, go: bool = False):
    """Yields (basin, its months). Refuses the whole asking, before the pack is touched, if one basin is not in build, or if flow is asked for without a GO."""
    if kind not in ("weather", "flow"):
        raise ValueError(f"{kind}: weather or flow")
    if kind == "flow" and not go:
        raise PermissionError("flow is shut until the GO")
    if bad := sorted(set(ids) - build(split, pack)):
        raise PermissionError(f"not build basins: {bad[:5]}")
    for i in sorted(ids):
        with z.open(PACKS[pack]["name"].format(i)) as f:
            yield i, months(io.TextIOWrapper(f, "utf-8", newline=""), PACKS[pack][kind])


def rows(job) -> list[list]:
    pack, kind, ids, split, go = job
    with zipfile.ZipFile(io.BufferedReader(Far(PACKS[pack]["url"]), 1 << 19)) as z:
        return [[i, m, v[0], *(f"{x:.4f}" for x in v[1:])] for i, by in take(z, pack, kind, ids, split, go) for m, v in by.items()]


def main(kind: str, split: Path, go: bool) -> None:
    """The two servers side by side, one reader each: Zenodo turns away more."""
    if kind == "flow" and not go:
        raise PermissionError("flow is shut until the GO")
    ids = {pack: sorted(build(split, pack)) for pack in PACKS}
    jobs = [(pack, kind, ids[pack], split, go) for pack in PACKS]
    with ThreadPoolExecutor(2) as ex:
        got = list(ex.map(rows, jobs))
    for pack, p in PACKS.items():
        path = TO / f"{pack.lower()}_{kind}_build.csv"
        with open(path, "w", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["gauge_id", "month", "days", *p[kind]])
            out.writerows(sorted(r for job, part in zip(jobs, got, strict=True) if job[0] == pack for r in part))
        print(path.name, len(ids[pack]), "basins")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), "--go" in sys.argv[3:])
