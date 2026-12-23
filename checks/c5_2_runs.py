"""5.2 Runs of dry and of cold years, dry winters and long droughts against rain and warmth in England since 1766 (experiments/runs.yaml)."""

import numpy as np

from wold.engine import draw

CHECK = dict(
    id="5.2", mark="the record's five-year clumping and three-year runs lie within the middle nine tenths of wold's", data=["checks/data/had*_monthly.txt"],
    licence="Open Government Licence v3, Met Office Hadley Centre (HadCET, HadUKP)", kind="split", parts=["build", "test"],
    expected="runs of five pass on all eight; single years fail on warmth over the whole year (experiments/runs.yaml)", levels=["full"], minutes=1,
)
SPANS = {"build": (1831, 1961), "test": (1766, 1896)}
SPAN, ROUND, BLOCK = 65, 15, 5
SEASONS = {"summer half": slice(3, 9), "year": slice(0, 12)}


def monthly(path) -> dict[int, np.ndarray]:
    rows = [ln.split() for ln in open(path, encoding="latin1")]
    return {int(r[0]): np.array(r[1:13], float) for r in rows if len(r) >= 13 and r[0].isdigit() and min(map(float, r[1:13])) > -90}


def yearly(months, first: int, part: slice, kind: str) -> np.ndarray:
    """Departures of a span's years from the mean of the 31 years round each, as far as the record goes."""
    x = {y: m[part].mean() for y, m in months.items()}
    out = []
    for y in range(first, first + SPAN):
        if y in x:
            near = np.mean([x[q] for q in range(y - ROUND, y + ROUND + 1) if q in x])
            out.append(x[y] / near if kind == "rain" else x[y] - near)
    return np.array(out)


def clump(x) -> float:
    five = np.convolve(x, np.ones(5) / 5, "valid")
    return float(5 * five.var() / x.var())


def runs(x) -> float:
    low = x <= np.quantile(x, 1 / 3)
    return float((low[2:] & low[1:-1] & low[:-2]).mean())


def by_month(months, first: int) -> np.ndarray:
    """A span's months, (years, 12), each over the mean of that calendar month in the 31 years round it."""
    return np.array([months[y] / np.mean([months[q] for q in range(y - ROUND, y + ROUND + 1) if q in months], 0) for y in range(first, first + SPAN)])


def droughts(m) -> dict[str, float]:
    """Dry winters, and the driest totals of many months, of years laid end to end."""
    m = m.ravel()
    winter = m[9:-3].reshape(-1, 12)[:, :6].mean(1)
    out = {"winters clump": clump(winter), "winters runs": runs(winter)}
    for n in (18, 24, 36):
        total = np.convolve(m, np.ones(n) / n, "valid")
        out |= {f"{n} months lowest": float(total.min()), f"{n} months 1 in 20": float(np.quantile(total, 0.05))}
    return out


def score(records, part: str, block: int):
    out, inside = {}, {}
    for kind, months in records.items():
        for name, months_of in SEASONS.items():
            spans = [yearly(months, y, months_of, kind) for y in SPANS[part]]
            for what, f in (("clump", clump), ("runs", runs)):
                k = f"{kind} {name} {what}"
                seen = np.mean([f(x) for x in spans])
                made = np.mean([[f(x[draw(s, SPAN, SPAN, block)]) for s in range(400)] for x in spans], 0)
                inside[k] = bool(np.quantile(made, 0.05) <= seen <= np.quantile(made, 0.95))
                out |= {k: float(seen), f"{k} wold": float(made.mean())}
    spans = [by_month(records["rain"], y) for y in SPANS[part]]
    seen = [droughts(x) for x in spans]
    deals = [[droughts(x[draw(s, SPAN, SPAN, block)]) for s in range(400)] for x in spans]
    for k in seen[0]:
        made = np.mean([[d[k] for d in v] for v in deals], 0)
        out |= {k: float(np.mean([v[k] for v in seen])), f"{k} wold": float(made.mean())}
        inside[k] = bool(np.quantile(made, 0.05) <= out[k] <= np.quantile(made, 0.95))
    return out, inside


def run(level, data):
    records = {"rain": monthly(data.file("hadewp_monthly.txt")), "warmth": monthly(data.file("hadcet_monthly.txt"))}
    (_, apart), (out, inside) = (score(records, data.part, b) for b in (1, BLOCK))
    lost = [k for k, ok in inside.items() if not ok]
    return dict(value=float(np.mean(list(inside.values()))), unit="share of 16 measures within wold's spread", better="higher", n=len(inside), passed=not lost,
                baseline=float(np.mean(list(apart.values()))), parts=out,
                note=f"years dealt in runs of {BLOCK}, an option that is off by default" + "".join(f"; outside: {k} {out[k]:.2f}, wold {out[k + ' wold']:.2f}" for k in lost))
