"""Building, 3.4. Can mapped channel width explain shallow summer sections?"""

import csv
import sys
from pathlib import Path

import numpy as np
from summer_depth import factor, impoundment, in_month, interval, l1_fit, sample

from wold import rivers


def compare(build, spent, widths, output=None):
    s = {k: np.r_[build[k], spent[k]] for k in build}
    with Path(widths).open() as f:
        rows = {(float(r["x"]), float(r["y"])): r for r in csv.DictReader(f)}
    matched = [rows[key] for key in zip(s["x"], s["y"], strict=True)]
    width = np.array(
        [
            float(r["r100"]) if r["r100"] and float(r["distance"]) <= 25 else np.nan
            for r in matched
        ]
    )
    y, mean, slope = s["depth_m"], s["mean"], s["slope"]
    block = (s["x"] // 50000 * 100 + s["y"] // 50000).astype(int)
    fold = (block // 100 + 7 * (block % 100)) % 5
    train = np.arange(len(y)) < len(build["pixel"])
    riffle = s["at"] == "riffle"
    run = s["at"] == "run or glide"
    station = (s["q"] / mean) ** rivers.P["station_depth_exp"]
    target = np.log(y / station)
    plain = np.c_[np.ones(len(y)), np.log(mean), np.log(slope)]
    designs = {
        "summer": plain,
        "matched": np.where(np.isfinite(width[:, None]), plain, np.nan),
        "mapped": np.c_[plain, np.log(width)],
        "specific": np.c_[plain, np.log(mean / s["area"])],
        "seasonal": np.c_[plain, np.log(s["q"] / mean)],
        "observed": np.c_[plain, np.log(s["width_m"])],
    }
    baseline = rivers.depth(s["q"], mean, slope)
    predictions = {}
    summer_run = np.empty_like(y)
    for name, x in designs.items():
        valid = np.isfinite(x).all(axis=1)
        model = predictions.get("summer", baseline).copy()
        for k in range(6):
            fit = train & (fold != k) & (s["flag"] == "NO") & valid
            out = (train & (fold == k) if k < 5 else ~train) & valid
            sections = []
            for where in (run, riffle):
                take = fit & where
                b = l1_fit(x[take], target[take])
                if k == 5:
                    print(name, take.sum(), b)
                sections.append(station[out] * np.exp(x[out] @ b))
            deep, shallow = sections
            if name == "mapped":
                # Change only the riffle, keeping the original run as its ceiling.
                control = predictions.setdefault(
                    "riffle_only", predictions["summer"].copy()
                )
                control[out & riffle] = np.minimum(summer_run[out], shallow)[
                    riffle[out]
                ]
            if name == "summer":
                summer_run[out] = deep
            model[out & run] = deep[run[out]]
            model[out & riffle] = np.minimum(deep, shallow)[riffle[out]]
        predictions[name] = model
    mask = ~train & riffle
    actual = rivers.depth(
        s["q"][mask],
        mean[mask],
        slope[mask],
        "riffle",
        summer=True,
        section_m=width[mask],
    )
    np.testing.assert_allclose(actual, predictions["riffle_only"][mask], rtol=1e-5)
    predictions["riffle_only"][mask] = actual
    hits = {key: (factor(v, y) <= 1.5).astype(int) for key, v in predictions.items()}
    print(list(hits))
    for part in (train, ~train):
        for group in (
            part,
            riffle,
            run,
            np.isfinite(width) & riffle,
            np.isfinite(width) & run,
        ):
            m = part & group
            print(
                m.sum(),
                [int(v[m].sum()) for v in hits.values()],
                [
                    interval(block[m], (hits[a] - hits[b])[m]).tolist()
                    for a, b in (
                        ("mapped", "summer"),
                        ("mapped", "matched"),
                        ("riffle_only", "summer"),
                    )
                ],
            )
    if output:
        with Path(output).open("x") as f:
            writer = csv.writer(f)
            writer.writerow(["build", "block", "location", "mapped_width_m", *hits])
            writer.writerows(
                zip(train, block, s["at"], width, *hits.values(), strict=True)
            )


def main(network, rhs, widths, output=None):
    net = rivers.Network.load(network)
    flags = impoundment(rhs)
    parts = []
    for part in ("build", "test"):
        s = sample(net, part, flags)
        at = s["pixel"]
        q, mean, slope = in_month(net, at, s["month"])
        parts.append(dict(s, q=q, mean=mean, slope=slope, area=net.area_km2[at]))
    compare(*parts, widths, output)


if __name__ == "__main__":
    main(*sys.argv[1:])
