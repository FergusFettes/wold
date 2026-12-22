"""Effects of each switch and pair from switches.py's table, judged by the spec's rule.

uv run python experiments/effects.py out/e1/run
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

RELATIVE = {"basal_area"}
UNJUDGED = {"settle_years"}  # missing wherever a run has not settled, which is not at random
# The simple store steps by the month, as ForClim's does. `converged` puts the finely stepped store in its place, so
# what the month alone does cannot pass for an effect of soil layers.
ARMS = {"monthly": ("simple", "detailed"), "converged": ("fine", "detailed"), "step": ("simple", "fine")}


def arms(d: pd.DataFrame, spec: dict) -> pd.DataFrame:
    if len(spec["factors"].get("soil", [])) != 3:
        return effects(d, spec).assign(arm="monthly")
    of = lambda d, two, drop=(): effects(d[d["soil"].isin(two)], spec | {"factors": {k: v for k, v in (spec["factors"] | {"soil": list(two)}).items() if k not in drop}})  # noqa: E731
    out = [of(d, two).assign(arm=arm) for arm, two in ARMS.items()]
    if spec["factors"].get("weather") == ["off", "simple"]:  # each switch again with yearly weather alone, not averaged with the average year
        dry = d[d["weather"] == "simple"]
        out += [of(dry, ARMS[arm], ("weather",)).assign(arm=f"{arm}, yearly weather") for arm in ("monthly", "converged")]
    return pd.concat(out, ignore_index=True)


def effects(d: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """One row a supply, place, outcome and switch (or pair): the mean over the other switches, and half the width of
    its 95 % interval over seeds. An effect is the upper level less the lower; a pair's is half the change one makes to the other's."""
    names = list(spec["factors"])
    sign = {f: {lo: -1, hi: 1} for f, (lo, hi) in spec["factors"].items()}
    terms = [(f,) for f in names] + list(itertools.combinations(names, 2))
    s = {f: d[f].map(sign[f]) for f in names}
    rows = []
    for term in terms:
        x = d["value"] * np.prod([s[f] for f in term], axis=0)
        by = x.groupby([d["supply"], d["place"], d["outcome"], d["seed"]]).agg(lambda v: v.mean(skipna=False)).unstack() * 2
        n = by.notna().sum(axis=1)
        half = by.std(axis=1, ddof=1) / np.sqrt(n) * student.ppf(0.975, (n - 1).where(n > 1))
        rows.append(pd.DataFrame({"effect": by.mean(axis=1), "half": half}).assign(switch=" x ".join(term)))
    out = pd.concat(rows).reset_index()
    level = d.groupby(["supply", "place", "outcome"])["value"].mean().rename("level").reset_index()
    out = out.merge(level)
    rel = out["outcome"].isin(RELATIVE)
    out.loc[rel, ["effect", "half"]] = out.loc[rel, ["effect", "half"]].div(out.loc[rel, "level"].clip(lower=1e-9), axis=0)
    return out


def judge(e: pd.DataFrame, bars: dict) -> pd.DataFrame:
    kind = e["outcome"].where(~e["outcome"].str.startswith("share_"), "share")
    bar = kind.map({k: v for k, v in bars.items() if k not in UNJUDGED})
    e = e.assign(kind=kind, bar=bar)[bar.notna()]
    size = e["effect"].abs()
    e["verdict"] = np.select([(size >= e["bar"]) & (size > e["half"]), size + e["half"] < e["bar"]], ["matters", "no"], "unclear")
    return e


def summary(e: pd.DataFrame) -> pd.DataFrame:
    """One verdict a supply, place, switch and kind of outcome; for shares, any one species is enough."""
    rank = {"no": 0, "unclear": 1, "matters": 2}
    e = e.assign(rank=e["verdict"].map(rank), size=e["effect"].abs())
    top = e.sort_values(["rank", "size"]).groupby(["arm", "supply", "switch", "place", "kind"], sort=False).tail(1)
    return top[["arm", "supply", "switch", "place", "kind", "outcome", "effect", "half", "verdict"]].sort_values(["arm", "supply", "switch", "kind", "place"])


def verdicts(root: Path) -> tuple[pd.DataFrame, dict]:
    spec = json.loads((root / "run.json").read_text())["spec"]
    spec["factors"] = {k: v for k, v in spec["factors"].items() if len(v) > 1}
    e = judge(arms(pd.read_csv(root / "table.csv", keep_default_na=False, na_values={"value": [""]}), spec), spec["matters"])
    e.to_csv(root / "effects.csv", index=False)
    s = summary(e)
    s.to_csv(root / "verdicts.csv", index=False)
    return s, spec


def main():
    """One run, or two of the same design (bins, individuals): a verdict is firm where both give it, in the same direction."""
    roots = [Path(a) for a in sys.argv[1:]]
    s, spec = verdicts(roots[0])
    order = [" x ".join(t) for n in (1, 2) for t in itertools.combinations(spec["factors"], n)]
    print(s.groupby(["arm", "supply", "kind", "switch"])["verdict"].value_counts().unstack(fill_value=0).reindex(order, level=3).dropna(how="all").to_string())
    if len(roots) > 1:
        keys = ["arm", "supply", "switch", "place", "kind"]
        both = s.merge(verdicts(roots[1])[0], on=keys, suffixes=("", "_2"))
        same = (both["verdict"] == both["verdict_2"]) & (both["verdict"] != "unclear")
        way = (both["outcome"] == both["outcome_2"]) & (np.sign(both["effect"]) == np.sign(both["effect_2"]))
        both["firm"] = same & (way | (both["verdict"] == "no"))
        both.to_csv(roots[1] / "agreement.csv", index=False)
        print("\nfirm verdicts, of all, on the places both grew")
        print(both.groupby(["arm", "kind", "switch"])["firm"].agg(["sum", "size"]).reindex(order, level=2).to_string())


if __name__ == "__main__":
    main()
