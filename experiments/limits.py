"""Which signal of the yearly weather changes the forest. uv run python experiments/limits.py out/e1/yearly/limits

Basal area and the largest species changes, m2/ha, against the average year; one line a place, seed supply and set of varying signals."""

import sys
from pathlib import Path

import pandas as pd

SIGNALS = ["drought", "degree_days", "cold", "warm"]


def main():
    root = Path(sys.argv[1])
    d = pd.read_csv(root / "table.csv", keep_default_na=False, na_values={"value": [""]})
    d["varies"] = ["nothing" if w == "off" else "+".join(s for s in SIGNALS if s not in h.split("+")) or "nothing, held" for w, h in zip(d["weather"], d["hold"], strict=True)]
    v = d.pivot_table(index=["place", "supply", "varies", "seed"], columns="outcome", values="value")
    shares = v.filter(like="share_")
    area = shares.mul(v["basal_area"], axis=0).rename(columns=lambda c: c[6:]).assign(all=v["basal_area"], growth_stops=100 * v["growth_stops"])
    base = area.xs("nothing", level="varies")
    change = area.sub(base.reindex(area.index.droplevel("varies")).set_axis(area.index))
    m, sd, n = (getattr(change.groupby(level=[0, 1, 2]), k)() for k in ("mean", "std", "count"))
    m["interval"] = sd["all"] / n["all"] ** 0.5 * 2.776  # 95 % for five seeds
    assert (n["all"] == 5).all()
    m.to_csv(root / "signals.csv")
    for (place, supply), g in m.groupby(level=[0, 1]):
        print(f"\n{place}, seed {supply}: {base.loc[(place, supply), 'all'].mean():.1f} m2/ha in the average year")
        for (_, _, varies), r in g.iterrows():
            t = r.drop(["all", "interval", "growth_stops"]).sort_values(key=abs, ascending=False).head(5)
            print(f"  {varies:32s} {r['all']:+6.1f} +-{r['interval']:4.1f}  stops {r['growth_stops']:+5.1f} %  " + ", ".join(f"{k} {x:+.1f}" for k, x in t.items()))


if __name__ == "__main__":
    main()
