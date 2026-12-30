"""Building, 3.4. Fit summer depths separately for riffles and runs."""

import csv
import io
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import openpyxl
from river_width_floods import LocalData, l1_fit
from rivers_data import by_area, factor, in_month, survey

from wold import rivers


def impoundment(path, dates=None):
    """Join the survey flag only to visits represented in the open file."""
    with LocalData().file("river_survey.csv").open() as f:
        rows = {
            r["site"]: r for r in csv.DictReader(f) if r["part"] in ("build", "test")
        }
    with zipfile.ZipFile(path) as z:
        book = openpyxl.load_workbook(
            io.BytesIO(z.read(z.namelist()[0])), read_only=True
        )
    visits = defaultdict(list)
    it = book["Data"].values
    header = next(it)
    for values in it:
        site = str(values[header.index("SITE_ID")])
        if site not in rows:
            continue
        r = rows[site]
        v = dict(zip(header, values, strict=True))
        if v["HMS_CLASS"] not in (1, 2):
            continue
        try:
            date = datetime.strptime(v["SURVEY_DATE"], "%d/%m/%Y")
            dims = tuple(
                float(v["CHANNEL_" + k])
                for k in ("BANKFULL_WIDTH", "WATER_WIDTH", "WATER_DEPTH")
            )
        except (TypeError, ValueError):
            continue
        if (
            r["at"]
            and str(v["LOCATION_OF_MEASUREMENT"] or "").strip().lower() != r["at"]
        ):
            continue
        if date.month == int(r["month"]) and dims == tuple(
            float(r[k]) for k in ("bankfull_m", "width_m", "depth_m")
        ):
            visits[site].append((date, v["WATER_IMPOUNDED_DESCRIPTION"]))
    book.close()
    flags = {}
    for site, r in rows.items():
        if not visits[site]:
            raise ValueError(f"Unmatched open visit at {site}, {r['at']}")
        date = max(d for d, _ in visits[site])
        choices = {f for d, f in visits[site] if d == date}
        flag = choices.pop() if len(choices) == 1 else "ambiguous"
        key = tuple(float(r[k]) for k in KEYS)
        assert key not in flags
        flags[key] = flag
        if dates is not None:
            dates[key] = date.date()
    return flags


KEYS = ("x", "y", "month", "bankfull_m", "width_m", "depth_m")


def sample(net, part, flags):
    s, at, _ = survey(LocalData(), net, part)
    summer = (s["month"] >= 5) & (s["month"] <= 9)
    f = np.array([flags[key] for key in zip(*(s[k] for k in KEYS), strict=True)])
    return {k: v[summer] for k, v in s.items()} | {
        "pixel": at[summer],
        "flag": f[summer],
    }


def interval(block, diff):
    _, group = np.unique(block, return_inverse=True)
    size = np.bincount(group)
    change = np.bincount(group, weights=diff)
    limits = []
    for seed in (1, 2, 3):
        draw = np.random.default_rng(seed).integers(len(size), size=(2000, len(size)))
        limits.extend(
            np.quantile(change[draw].sum(1) / size[draw].sum(1), (0.05, 0.95))
        )
    return np.round(100 * np.array([diff.mean(), min(limits), max(limits)]), 2)


def main(net, flags, output=None):
    build, spent = (sample(net, p, flags) for p in ("build", "test"))
    s = {k: np.r_[build[k], spent[k]] for k in build}
    at, y = s["pixel"], s["depth_m"]
    q, mean, slope = in_month(net, at, s["month"])
    block = (s["x"] // 50000 * 100 + s["y"] // 50000).astype(int)
    fold = (block // 100 + 7 * (block % 100)) % 5
    train = np.arange(len(y)) < len(build["pixel"])
    riffle = s["at"] == "riffle"
    run = s["at"] == "run or glide"
    free = s["flag"] == "NO"
    held = np.array([str(v).startswith("YES") for v in s["flag"]])
    base = rivers.depth(q, mean, slope)
    old = np.where(riffle, rivers.depth(q, mean, slope, "riffle"), base)
    pred = {"current": old, "constant": np.empty_like(y), "area": np.empty_like(y)}
    # Separate hydraulic geometry by measurement location. Keep unclassified
    # visits on the existing rule throughout. No flag needed at prediction time.
    x = np.c_[np.ones(len(y)), np.log(mean), np.log(slope)]
    station = (q / mean) ** rivers.P["station_depth_exp"]
    for k in range(6):
        fit = train & (fold != k)
        out = train & (fold == k) if k < 5 else ~train
        pred["constant"][out] = np.median(y[fit])
        pred["area"][out] = by_area(net, at[fit], y[fit], at[out])
        for name, use in (("all", fit), ("free", fit & free)):
            if name == "free":
                take = use & riffle
                put = out & riffle
                z = x[:, [0, 2]]
                b = l1_fit(z[take], np.log(y[take] / base[take]))
                share = np.exp(np.minimum(0, z[put] @ b))
                pred.setdefault("share", old.copy())[put] = base[put] * share
                if k == 5:
                    print(name, "log share", b)
            estimates = {}
            for kind, where in (("run", run), ("riffle", riffle)):
                take = use & where
                b = l1_fit(x[take], np.log(y[take] / station[take]))
                estimates[kind] = station[out] * np.exp(x[out] @ b)
                if k == 5:
                    print(name, kind, take.sum(), b)
            run_depth, shallow = estimates["run"], estimates["riffle"]
            model = pred.setdefault(name, old.copy())
            model[out & run] = run_depth[run[out]]
            model[out & riffle] = np.minimum(shallow, run_depth)[riffle[out]]
            if name == "free":
                uncapped = pred.setdefault("uncapped", old.copy())
                uncapped[out & run] = run_depth[run[out]]
                uncapped[out & riffle] = shallow[riffle[out]]
    assert all(np.all(np.isfinite(v) & (v > 0)) for v in pred.values())
    hits = {k: (factor(v, y) <= 1.5).astype(int) for k, v in pred.items()}
    print(list(hits))
    for label, part in (("build CV", train), ("spent", ~train)):
        print(label, Counter(s["flag"][part]))
        for name, subset in (
            ("full", part),
            ("no", free),
            ("yes", held),
            ("unknown", ~(held | free)),
            ("riffle", riffle),
            ("run", run),
            ("other", ~(riffle | run)),
            ("free riffle", free & riffle),
            ("free run", free & run),
        ):
            m = part & subset
            print(
                name,
                m.sum(),
                [int(v[m].sum()) for v in hits.values()],
                interval(block[m], (hits["free"] - hits["current"])[m]),
                "median ratio",
                np.round(
                    [np.median(pred[key][m] / y[m]) for key in ("current", "free")], 3
                ),
            )
        for key in ("area", "all", "share"):
            print(
                "free minus",
                key,
                interval(block[part], (hits["free"] - hits[key])[part]),
            )
    if output:
        with Path(output).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["part", "summer_row", "block", "location", "flag", *hits])
            for i in range(len(y)):
                writer.writerow(
                    [
                        "build" if train[i] else "spent",
                        i if train[i] else i - train.sum(),
                        block[i],
                        s["at"][i],
                        s["flag"][i],
                        *(v[i] for v in hits.values()),
                    ]
                )


if __name__ == "__main__":
    main(rivers.Network.load(sys.argv[1]), impoundment(sys.argv[2]), *sys.argv[3:])
