"""Building. Compare bank rules and successive RHS visits on the open 3.3 sites."""

import csv
import io
import sys
import zipfile
from collections import defaultdict
from datetime import datetime

import numpy as np
import openpyxl
from river_width_floods import DATA, LocalData
from rivers_data import in_month, survey
from summer_depth import KEYS, interval

from wold import habitat, rivers


def previous(path):
    """Match the latest qualifying visit back to the split before taking its predecessor."""
    with (DATA / "river_survey.csv").open() as f:
        sites = {
            r["site"]: r for r in csv.DictReader(f) if r["part"] in ("build", "test")
        }
    visits = defaultdict(lambda: defaultdict(set))
    with zipfile.ZipFile(path) as archive:
        book = openpyxl.load_workbook(
            io.BytesIO(archive.read(archive.namelist()[0])), read_only=True
        )
    rows = book["Data"].values
    header = next(rows)
    index = header.index("SITE_ID")
    for row in rows:
        site = str(row[index])
        if site not in sites:
            continue
        v = dict(zip(header, row, strict=True))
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
        if all(x > 0 for x in dims):
            visits[site][date].add(dims)
    book.close()
    pairs = {}
    for site, dates in visits.items():
        if len(dates) < 2:
            continue
        old, new = sorted(dates)[-2:]
        key = tuple(float(sites[site][k]) for k in KEYS)
        if new.month == key[2] and dates[new] == {key[3:]} and len(dates[old]) == 1:
            assert key not in pairs
            pairs[key] = ((new - old).days, old.month, *next(iter(dates[old])))
    for part in ("build", "test"):
        sample = [
            (key, pairs[key])
            for r in sites.values()
            if r["part"] == part and (key := tuple(float(r[k]) for k in KEYS)) in pairs
        ]
        print(
            "Before matching the map",
            part,
            len(sample),
            "water",
            sum(hit(key[4], visit[3]) for key, visit in sample),
            "depth",
            sum(hit(key[5], visit[4]) for key, visit in sample),
        )
    return pairs


def hit(a, b):
    return (np.maximum(a, b) <= 1.5 * np.minimum(a, b)).astype(int)


def compare(net, part, pairs):
    s, at, _ = survey(LocalData(), net, part)
    block = s["x"] // 50000 * 100 + s["y"] // 50000
    q, mean, _ = in_month(net, at, s["month"])
    model = hit(rivers.width(q, mean), s["width_m"])
    print(part, len(at), model.sum())
    banks = []
    for rule in ("hey", "rhs"):
        w = habitat.channel_width(mean * rivers.YEAR_S / 1e3, rule=rule)
        banks.append(hit(w, s["bankfull_m"]))
        print(rule, banks[-1].sum(), np.median(habitat.bank_top(w)))
    print("bank gain", interval(block, banks[1] - banks[0]))
    keys = list(zip(*(s[k] for k in KEYS), strict=True))
    idx = np.array([i for i, k in enumerate(keys) if k in pairs], dtype=int)
    print("pairs", len(idx))
    assert len(idx), f"No repeat visits for {part}"
    return np.column_stack(
        (
            block[idx],
            model[idx],
            s["month"][idx],
            s["width_m"][idx],
            s["bankfull_m"][idx],
            s["depth_m"][idx],
            [pairs[keys[i]] for i in idx],
        )
    )


def repeats(rows):
    block, model, current, width, full, deep, lag, month, bank, water, depth = rows.T
    print(
        "days",
        np.percentile(lag, [0, 50, 100]),
        "blocks",
        len(np.unique(block)),
        "identical",
        ((width == water) & (full == bank) & (deep == depth)).sum(),
    )
    for label, i in [
        ("all", month > 0),
        ("summer", (month >= 5) & (month <= 9) & (current >= 5) & (current <= 9)),
        ("same month", month == current),
        ("year apart", lag >= 365),
        ("dimensions changed", (width != water) | (full != bank) | (deep != depth)),
    ]:
        if not i.any():
            continue
        agree = hit(water[i], width[i])
        print(
            label,
            i.sum(),
            agree.sum(),
            interval(block[i], agree),
            "bank",
            hit(bank[i], full[i]).sum(),
            "depth",
            hit(depth[i], deep[i]).sum(),
            "model",
            model[i].sum(),
            "repeat minus model",
            interval(block[i], agree - model[i]),
        )


if __name__ == "__main__":
    pairs = previous(sys.argv[2])
    net = rivers.Network.load(sys.argv[1])
    samples = [compare(net, part, pairs) for part in ("build", "test")]
    for sample in [*samples, np.vstack(samples)]:
        repeats(sample)
