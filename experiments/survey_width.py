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


def compare_banks(net, path):
    with Path(path).open() as f:
        bank = {(float(r["x"]), float(r["y"])): float(r["width"] or "nan") for r in csv.DictReader(f)}

    def features(part):
        s, at, _ = survey(Survey(), net, part)
        widths = np.array([bank[k] for k in zip(s["x"], s["y"], strict=True)])
        present = widths > 0
        q = net.mean[at]
        x = np.c_[np.ones(len(at)), np.log(q), np.log(q / net.area_km2[at])]
        full = np.c_[x, present, np.log(np.where(present, widths, 1)), present * np.log(q)]
        blocks = (s["x"] // 50000 * 100 + s["y"] // 50000).astype(int)
        flow, mean, _ = in_month(net, at, s["month"])
        return full, s["width_m"], blocks, widths, at, rivers.width(flow, mean)

    x, y, blocks, widths, _, old = features("build")
    xt, yt, bt, wt, at, prev = features("test")
    fold = (blocks // 100 + 7 * (blocks % 100)) % 5
    cv = np.empty((3, len(y)))
    for k in range(5):
        out = fold == k
        cv[:, out] = predict(x[~out], y[~out], x[out])
    print(l1_fit(x, np.log(y)))
    spent = predict(x, y, xt)
    shipped = rivers.survey_width(net.mean[at], net.area_km2[at], wt)
    np.testing.assert_allclose(shipped, spent[1], rtol=1e-5)
    spent[1] = shipped
    for name, seen, block, pred, w, monthly in (
        ("build CV", y, blocks, cv, widths, old),
        ("spent", yt, bt, spent, wt, prev),
    ):
        print(name, (w > 0).sum(), len(w))
        base = (factor(pred[0], seen) <= 1.5).astype(float)
        before = (factor(monthly, seen) <= 1.5).astype(float)
        print("fallback vs monthly", boot_share(block, (factor(pred[1], seen) <= 1.5).astype(float), before))
        for label, p in zip(("raw", "fallback", "separate"), (np.where(w > 0, w, pred[0]), pred[1], pred[2]), strict=True):
            hit = (factor(p, seen) <= 1.5).astype(float)
            print(label, base.mean(), hit.mean(), hit[w > 0].mean(), hit[~(w > 0)].mean(), boot_share(block, hit, base))


def predict(x, y, xt):
    plain = np.exp(xt[:, :3] @ l1_fit(x[:, :3], np.log(y)))
    separate = np.exp(xt @ l1_fit(x, np.log(y)))
    return np.stack([plain, np.where(xt[:, 3], separate, plain), separate])


if __name__ == "__main__":
    network = rivers.Network.load(sys.argv[1])
    if sys.argv[3] == "--banks":
        compare_banks(network, sys.argv[4])
    else:
        main(network)
