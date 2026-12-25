"""Lime's one line of rings, southern Belgium, beside beech's: does it contradict the slopes lime borrows? (drought_lime.yaml)

uv run --with-editable WEALD python experiments/drought_lime.py RINGS.csv SITES.csv"""

import csv
import sys
from collections import defaultdict

import numpy as np
import yaml
from drought_judges import BEFORE, DRIEST, LEAST_LOSS, LEAST_SHORT, index
from drought_line import ENDS, line

from wold.sources import Raw, records
from wold.sources.climate import thornthwaite


def main(path, sites):
    count = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        count[r["kind"]][int(r["year"])] = float(r["grew"])
    raw, e = Raw.default(), yaml.safe_load(ENDS["warmth"].read_text())
    slopes = {"lime": e["lent"], "beech": e["slopes"]["beech"]}
    places = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open(sites))]
    weather = [(lat, records.terraclimate(raw, lon, lat)) for lat, lon in places]
    for store in (170.0, 90.0):
        i = np.mean([index(c["pr"][None], thornthwaite(c["tas"], np.full(len(c["tas"]), lat))[None], c["tas"][None], store, True)[0] for lat, c in weather], 0)
        at = {int(y): n for n, y in enumerate(weather[0][1]["years"]) if n}
        lost, after = {}, {}
        for years, says in ((None, "all its years"), (sorted(set(count["lime"]) & set(count["beech"])), "the years of both")):
            for kind, own in count.items():
                ys = [y for y in years or sorted(own) if y in at and all(b in own and b in at for b in range(y - BEFORE, y))]
                k = np.array([at[y] for y in ys])
                before = k[:, None] - np.arange(1, BEFORE + 1)
                gone = 1 - np.array([own[y] / np.mean([own[b] for b in range(y - BEFORE, y)]) for y in ys])
                dry = np.argsort(i[k], kind="stable")[: max(1, round(DRIEST * len(ys)))]
                for when, on in (("driest tenth", dry), ("1976", np.array([ys.index(1976)]))):
                    ours = {n: float((1 - line(b, 1 - i[k[on]]) / line(b, 1 - i[before[on]]).mean(1)).mean()) for n, b in slopes[kind].items()}
                    lost[kind, when] = c = float(gone[on].mean())
                    after[kind, when] = c + float(np.mean([1 - own[ys[j] + 1] / np.mean([own[b] for b in range(ys[j] - BEFORE, ys[j])]) for j in on if ys[j] + 1 in own]))
                    fits = "" if (1 - i[k[on]]).mean() < LEAST_SHORT else "; inside" if ours["kind"] / 2 <= c <= 2 * ours["hard"] else "; OUTSIDE"
                    print(f"{store:.0f} mm, {says}, {kind}, {when} ({', '.join(str(ys[j]) for j in on)}): shortage {(1 - i[k[on]]).mean():.2f}, counted {c:.2f}, ours {ours['kind']:.2f} to {ours['hard']:.2f}{fits}")
            for name, of in (("the year itself", lost), ("with the year after", after)):
                pair = [of["lime", w] / of["beech", w] for w in ("driest tenth", "1976")]
                print(f"  lime's mean loss over beech's, {name}: driest tenth {pair[0]:.2f}, 1976 {pair[1]:.2f}")
                if store == 170 and years and of is lost:
                    small = min(of["beech", w] for w in ("driest tenth", "1976")) < LEAST_LOSS
                    lo, hi = min(pair), max(pair)
                    print("  VERDICT:", "nothing said" if small else "does not contradict what lime borrows" if lo >= 0.5 and hi <= 1 else "too hard at the hard end" if hi < 0.4 else "nothing said")


if __name__ == "__main__":
    main(*sys.argv[1:])
