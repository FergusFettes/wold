"""Fetch MIDAS Open station records (Met Office, Open Government Licence v3), build and test places, each year's file checked by size and gzipped.

uv run python scripts/fetch_midas.py OUT [--dry] [--sealed]     --sealed takes the sealed places alone, for a folder nobody opens; needs a CEDA token in ~/.config/ceda/token, which goes to curl on a pipe; stops under 10 GB free"""

import csv
import gzip
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
TREE = "/badc/ukmo-midas-open/data/uk-{}-obs/dataset-version-202607/{}/{}_{}/qc-version-1"
TAKE = {"mean-wind": 60, "daily-weather": 60, "daily-temperature": 60, "daily-rain": 0}  # lowland stations, the longest records of each half in equal number
HILL_M, RAIN_YEARS, RAIN_TAKE, FREE_GB = 300, 30, 80, 10


def chosen(kept: bool) -> list[tuple[str, dict]]:
    rows, out = [r for r in csv.DictReader(open(ROOT / "checks/data/midas_split.csv")) if (r["part"] == "sealed") == kept and "moor-house" not in r["file"]], []
    long = lambda r: (int(r["first"]) - int(r["last"]), r["src_id"])  # noqa: E731
    for name, low in TAKE.items():
        have = [r for r in rows if name in r["sets"].split()]
        hills, rest = [r for r in have if float(r["height_m"]) > HILL_M], [r for r in have if float(r["height_m"]) <= HILL_M]
        if name == "daily-rain":
            other = {r["src_id"] for r in hills if len(r["sets"].split()) > 1}
            more = [r for r in hills if r["src_id"] not in other and -long(r)[0] >= RAIN_YEARS]
            hills, rest, low = [r for r in hills if r["src_id"] in other], more, RAIN_TAKE
        out += [(name, r) for r in hills]
        for part in ("sealed",) if kept else ("build", "test"):
            out += [(name, r) for r in sorted((r for r in rest if r["part"] == part), key=long)[: low // 2]]
    return out


def listing(path: str) -> list[dict]:
    try:
        ask = urllib.request.Request(f"https://data.ceda.ac.uk{path}?json", headers={"User-Agent": "wold"})
        return [x for x in json.load(urllib.request.urlopen(ask, timeout=60))["items"] if x["name"].endswith(".csv") and "capability" not in x["name"]]
    except urllib.error.HTTPError:
        return []


def main(out: Path, dry: bool, kept: bool) -> None:
    plan = chosen(kept)
    print({n: (sum(a == n for a, _ in plan), sum(int(r["last"]) - int(r["first"]) + 1 for a, r in plan if a == n)) for n in TAKE}, "stations and years", flush=True)
    if dry:
        return
    for k, (name, r) in enumerate(plan):
        if shutil.disk_usage(out).free < FREE_GB * 1e9:
            sys.exit("under 10 GB free: stopped")
        path = TREE.format(name, r["county"], r["src_id"].zfill(5), r["file"])
        to = out / name / f"{r['src_id'].zfill(5)}_{r['file']}"
        to.mkdir(parents=True, exist_ok=True)
        files = listing(path)
        want = [x for x in files if not (to / (x["name"] + ".gz")).exists()]
        if want:
            token = (Path.home() / ".config/ceda/token").read_text().strip()
            conf = f'header = "Authorization: Bearer {token}"\n' + "".join(f'url = "https://dap.ceda.ac.uk{path}/{x["name"]}?download=1"\noutput = "{to / x["name"]}"\n' for x in want)
            subprocess.run(["curl", "-sS", "--fail", "-A", "wold", "--parallel", "--parallel-max", "2", "--retry", "6", "--retry-delay", "5", "--max-time", "900", "-K", "-"], input=conf, text=True, check=False)
        bad = 0
        for x in want:
            f = to / x["name"]
            if f.exists() and f.stat().st_size == x["size"]:
                with open(f, "rb") as a, gzip.open(to / (x["name"] + ".gz"), "wb", 6) as b:
                    shutil.copyfileobj(a, b)
            else:
                bad += 1
            f.unlink(missing_ok=True)
        if bad or not files or k % 20 == 0:
            print(k + 1, "of", len(plan), name, r["file"], len(files), "files", f"{bad} FAILED" if bad else "", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--dry" in sys.argv, "--sealed" in sys.argv)
