"""Building, check 3.3. Run with the recorded network, directory holding river_survey.csv and gb-v1/natural."""

import csv
import sys
from pathlib import Path

import numpy as np
from river_width_floods import boot_share, l1_fit
from rivers_data import by_area, factor, in_month, survey
from scipy.ndimage import uniform_filter

from wold import rivers, store


class Survey:
    def file(self, name):
        return Path(sys.argv[2]) / name


def mapped(net):
    root = sys.argv[3]
    bounds = store.load_manifest(root, "open")["bounds"]
    water = store.fetch(bounds, root=root, groups=("static",)).fields["open_water_fraction"]
    r = ((bounds[3] - net.y) // 1000).astype(int)
    c = ((net.x - bounds[0]) // 1000).astype(int)
    expected = np.zeros(water.shape)
    np.add.at(expected, (r, c), rivers.RES * rivers.width(net.mean, net.mean))
    wet = np.nan_to_num(water.astype(float)) * 1e6
    return (uniform_filter(wet, 3) / np.maximum(uniform_filter(expected, 3), 1))[r, c]


def samples(net, part, ratios):
    s, at, _ = survey(Survey(), net, part)
    q, mean, _ = in_month(net, at, s["month"])
    area = net.area_km2[at]
    x = np.c_[np.ones(len(at)), np.log(mean), np.log(mean / area), np.log1p(ratios[at])]
    blocks = (s["x"] // 50000 * 100 + s["y"] // 50000).astype(int)
    return x, s["width_m"], blocks, rivers.width(q, mean), at


def main(net):
    ratios = mapped(net)
    x, y, blocks, old, at = samples(net, "build", ratios)
    xt, yt, bt, prev, other = samples(net, "test", ratios)
    fold = (blocks // 100 + 7 * (blocks % 100)) % 5
    cv = np.empty((3, len(y)))
    area = np.empty_like(y)
    flat = np.empty_like(y)
    for k in range(5):
        out = fold == k
        for i, count in enumerate((2, 3, 4)):
            cv[i, out] = np.exp(x[out, :count] @ l1_fit(x[~out, :count], np.log(y[~out])))
        flat[out] = np.median(y[~out])
        area[out] = by_area(net, at[~out], y[~out], other=at[out])
    fitted = [l1_fit(x[:, :n], np.log(y)) for n in (2, 3, 4)]
    print(fitted)
    spent = [np.exp(xt[:, :len(b)] @ b) for b in fitted]
    np.testing.assert_allclose(net.survey_width()[other], spent[1], rtol=1e-5)
    spent[1] = net.survey_width()[other]
    rows = []
    for name, seen, block, candidate, current, naive, constant in (
        ("build CV", y, blocks, cv, old, area, flat),
        ("spent", yt, bt, spent, prev, by_area(net, at, y, other=other), np.median(y)),
    ):
        print(name, len(seen))
        hit = (factor(candidate[1], seen) <= 1.5).astype(float)
        for label, base in (("current", current), ("constant", constant), ("area", naive), ("mean", candidate[0]), ("with map", candidate[2])):
            before = (factor(base, seen) <= 1.5).astype(float)
            print(label, before.mean(), hit.mean(), boot_share(block, hit, before))
            rows.extend(zip([name] * len(hit), range(len(hit)), block, [label] * len(hit), hit - before, strict=True))
    if len(sys.argv) == 5:
        with Path(sys.argv[4]).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("sample", "matched_row", "block", "baseline", "delta_hit"))
            writer.writerows(rows)


if __name__ == "__main__":
    main(rivers.Network.load(sys.argv[1]))
