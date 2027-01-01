"""Is the bare ground on cold wet hills grey or brown below? The surveyors' own colours in leak/3's holes (grey_holes.yaml). Grows nothing; building squares alone; sums only.

leak/3's folder on the path, then the ten paths of its cold_wales.py and STEP LANDIS LAND:
count  how many holes have layers to judge, and which fields are filled. Reads no colour
look   the colours, by the rule
split  added after it: bleached tops apart from wet ones, and the grid pits
Soil data (c) Cranfield University (LandIS), Open Licence; only for looking."""

import contextlib
import io
import re
import sys
from collections import Counter

import bare_holes as bh
import cold_wales as cw
import hill_peat
import numpy as np
import peat_part
import thin_top as tt

BARE, FAR, KM = ("bare", "thin", "deep"), (40, 70), (5, 10, 20)
GREY, TOP, PART, BROWN, DOUBT, UNTOLD = KINDS = (
    "grey",
    "grey over bright",
    "grey spots in brown",
    "brown",
    "doubt",
    "untold",
)
RUST = ("common", "many", "very many", "abundant")  # 2 % or more
ROCK = re.compile(
    "mudstone|shale|slate|siltstone|greywacke|phyllite|schist|argillaceous"
)
STEEP, FLAT = ("15", "25", "90"), ("03",)

NAMES = {
    "7": "gley",
    "8": "gley",
    "5": "brown soil",
    "6.1": "brown podzolic",
    "6.3": "drained podzol",
    "6.4": "gley podzol",
    "6.5": "podzol with a wet top",
}  # the survey's groups


def munsell(v):
    """Hue as a number (10R 10, 5YR 15, 10YR 20, yellower over 20), value, chroma; None if not a colour."""
    m = re.fullmatch(
        r"(?:(25|75|5|10|2\.5|7\.5)(R|YR|Y|GY|G|BG|B|PB|P|RP)|N)\s*(\d+(?:\.\d)?)\s*/\s*(\d*)",
        str(v or "").strip().upper(),
    )
    if not m:
        return None
    step = {"25": 2.5, "75": 7.5}.get(m[1], float(m[1] or 0))
    base = {"R": 0, "YR": 10, "Y": 20}.get(m[2], 30)
    value = float(m[3])
    return (
        (base + step if m[2] else 40.0),
        value / 10 if value > 10 else value,
        float(m[4] or 0),
    )


def greyish(c):
    return c is not None and c[1] > 3 and c[2] <= 2


def pale(c):
    return c is not None and ((c[1] > 4 and c[2] == 3) or (c[1] > 5 and c[2] == 4))


def ochreous(c):
    return c is not None and c[0] <= 20 and c[1] < 7 and c[2] > 4


def layer(r, organic_above, blank):
    """What one mineral layer under the topsoil shows, by the survey's rule. blank: what an empty mottle field means, "none" or "untold"."""
    c = munsell(r["MATRIX_COLOUR"])
    if c is None or (c[1] <= 3 and not ochreous(c)):
        return "dark"
    spots = [
        (r["MOTTLE_ABUND"], munsell(r["MOTTLE_COLOUR"])),
        (r["SUB_MOTTLE_ABUND"], munsell(r["SUB_MOTTLE_COLOUR"])),
    ]
    many = [s for a, s in spots if a in RUST]
    silent = r["MOTTLE_ABUND"] == "not recorded" or (
        r["MOTTLE_ABUND"] is None and blank == "untold"
    )
    if greyish(c) or pale(c):
        if any(ochreous(s) for s in many):
            return "rusty grey"
        if greyish(c):
            return "plain grey under peat" if organic_above else "plain grey"
        return "unsure" if silent else "bright"
    if any(greyish(s) or pale(s) for s in many):
        return "spotted"
    return "bright"


def hole(layers, site, far, blank="none", rock_doubt=False):
    """One of KINDS. Depth runs from the top of the mineral soil, so that peat does not push grey ground out of reach."""
    peat = [r for r in layers if "peat" in (r["TEXTURE"] or "").lower()]
    foot = max((r["LOWER_DEPTH"] for r in peat), default=0)
    mine = sorted(
        (
            r
            for r in layers
            if r not in peat
            and r["UPPER_DEPTH"] >= foot
            and r["LOWER_DEPTH"] > r["UPPER_DEPTH"]
        ),
        key=lambda r: r["UPPER_DEPTH"],
    )
    if not mine:
        return UNTOLD
    start = mine[0]["UPPER_DEPTH"]
    first_organic = (
        foot > 0
        or "humose" in (mine[0]["TEXTURE"] or "").lower()
        or "organic" in (mine[0]["TEXTURE"] or "").lower()
    )
    judged = (
        mine if foot > 0 else mine[1:]
    )  # a mineral topsoil is stained by roots and is not judged
    got = [layer(r, first_organic, blank) for r in judged]
    near = [i for i, r in enumerate(judged) if r["UPPER_DEPTH"] - start < far]
    grey_rock = [
        bool(ROCK.search(f"{r['STONE_TYPE']} {site['ROCKTYPE']}".lower()))
        for r in judged
    ]
    kinds = set()
    for i in near:
        k, below = got[i], [munsell(r["MATRIX_COLOUR"]) for r in judged[i + 1 :]]
        bright_below = any(ochreous(c) for c in below) and not any(
            g in ("rusty grey", "plain grey", "plain grey under peat")
            for g in got[i + 1 :]
        )
        if k in ("rusty grey", "plain grey under peat"):
            if bright_below:
                kinds.add(TOP)
            elif grey_rock[i] and (k != "rusty grey" or rock_doubt):
                kinds.add(DOUBT)
            else:
                kinds.add(GREY)
        elif k in ("plain grey", "unsure"):
            kinds.add(TOP if k == "plain grey" and bright_below else DOUBT)
        elif k == "spotted":
            kinds.add(PART)
        elif k == "bright":
            kinds.add(BROWN)
    return next((k for k in KINDS if k in kinds), UNTOLD)


def holes(paths, landis, land):
    """leak/3's holes, their depth class, and all their layers."""
    with contextlib.redirect_stdout(io.StringIO()):
        h, c = bh.depths(bh.logged(paths, landis, land), landis)
    at = np.array([hill_peat.squares(a["x"], a["y"]) for a in h]).astype(int)
    peat_part.only_building(at[:, 0], at[:, 1])
    of = {a["id"]: [] for a in h}
    for r in hill_peat.rows(landis, "AUGERprofile", "build"):
        if (
            r["AUGERID"] in of
            and r["UPPER_DEPTH"] is not None
            and r["LOWER_DEPTH"] is not None
        ):
            of[r["AUGERID"]].append(r)
    site = {
        r["AUGERID"]: r
        for r in hill_peat.rows(landis, "AUGERsite", "build")
        if r["AUGERID"] in of
    }
    return h, c, [of[a["id"]] for a in h], [site[a["id"]] for a in h], at


def count(paths, landis, land):
    h, c, layers, site, _ = holes(paths, landis, land)
    nation, slope = (np.array([a[k] for a in h]) for k in ("nation", "slope"))
    for n in ("Wales", "England"):
        for k, name in enumerate(BARE):
            q = [i for i in np.flatnonzero((nation == n) & (c == k))]
            mineral = [
                [r for r in layers[i] if "peat" not in (r["TEXTURE"] or "").lower()]
                for i in q
            ]
            flat = [r for m in mineral for r in m]
            full = (
                ", ".join(
                    f"{f.lower()} {100 * np.mean([r[f] is not None for r in flat]):.0f} %"
                    for f in (
                        "MATRIX_COLOUR",
                        "MOTTLE_ABUND",
                        "HORIZON_NOTATION",
                        "STONE_TYPE",
                    )
                )
                if flat
                else ""
            )
            told = sum(len(m) > (k == 0) for m in mineral)
            print(
                f"  {n}, {name}: {len(q)} holes, {told} with a mineral layer under the topsoil or peat; layers filled: {full}; foot of log, middle {np.median([max((r['LOWER_DEPTH'] for r in layers[i]), default=0) for i in q]):.0f} cm; steep {np.isin(slope[q], STEEP).sum()}, to 3 degrees {np.isin(slope[q], FLAT).sum()}; rock named {sum(site[i]['ROCKTYPE'] is not None for i in q)}; old card {sum(h[i]['id'].startswith('A1') for i in q)}"
            )


def line(name, kind, q, blocks, rng, of=KINDS):
    if q.sum() < 10:
        return print(f"    {name}: {q.sum()} holes, too few")
    i = np.flatnonzero(q)
    parts = []
    for k in of:
        v = kind[i] == k
        ends = [
            bh.spread(b[i], lambda t, v=v: v[t].mean(), rng) for b in blocks.values()
        ]
        parts.append(
            f"{k} {100 * v.mean():.0f} ("
            + "; ".join(f"{100 * a:.0f} to {100 * b:.0f}" for a, b in ends)
            + ")"
        )
    return print(
        f"    {name}, {len(i)} holes, {len(np.unique(blocks[10][i]))} blocks of 10 km: "
        + ", ".join(parts)
    )


def water(paths, h, at, land):
    """wold at each hole's square: share of ground with deep bog, and share with water within 70 cm in the growing season; where it was not grown, learned as in cold_wales.py."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    import wales_alone as wa

    s, _, n, on, _, like, _, runs = tt.setting(paths, land)
    f = s.free[:, None] / 5
    held = np.mean(
        [((r["season"][n] <= 0.7) * f).sum(1) for d in tt.DRAWS for r in runs[d]], 0
    )
    z, teach = wa.ground(land, paths[4]), np.flatnonzero(on & (s.wales | s.england))
    fit = HistGradientBoostingRegressor(
        max_iter=80,
        learning_rate=0.08,
        max_leaf_nodes=8,
        min_samples_leaf=30,
        random_state=0,
    ).fit(np.column_stack([like[k] for k in tt.LIKE])[teach], held[teach])
    own, where = (
        {tuple(v): held[i] for i, v in enumerate(s.g.at) if on[i]},
        {v: i for i, v in enumerate(zip(z["row"], z["col"], strict=True))},
    )
    x = np.column_stack([z[k] for k in tt.LIKE])
    told = [
        own.get(tuple(v), None)
        if tuple(v) in own
        else float(fit.predict(x[[where[tuple(v)]]])[0])
        for v in at
    ]
    return {
        "deep bog, % of ground": 100 * np.array([a["wold"] for a in h]),
        "water within 70 cm in the growing season, % of ground": 100
        * np.clip(told, 0, 1),
    }


def look(paths, landis, land):
    rng = np.random.default_rng(1501)
    h, c, layers, site, at = holes(paths, landis, land)
    nation, slope, use = (
        np.array([a[k] for a in h]) for k in ("nation", "slope", "use")
    )
    blocks = {km: cw.ground([(0, a["x"], a["y"]) for a in h], km) for km in KM}
    moor, sub = (
        np.isin(use, bh.MOOR),
        np.array([str(r["SUBGROUP"] or "") for r in site]),
    )
    ways = {
        "by the rule": {},
        "empty mottles untold": {"blank": "untold"},
        "rust on grey rock in doubt too": {"rock_doubt": True},
    }
    kind = {
        (w, far): np.array(
            [hole(a, b, far, **k) for a, b in zip(layers, site, strict=True)]
        )
        for w, k in ways.items()
        for far in FAR
    }
    every = np.ones(len(h), bool)
    main = kind["by the rule", 70]
    clear = ~np.isin(main, (DOUBT, UNTOLD))
    wet = np.isin(main, (GREY, TOP))
    print(
        "CAN THE RULE SEE WETNESS? wet = grey or grey over bright, of holes that can be told, to 70 cm"
    )
    checks = {
        "where the ground lies: peat of 40 cm or more, beside bare holes on 11 degrees or more": (
            c == 2,
            (c == 0) & np.isin(slope, STEEP),
        ),
        "slope alone, bare holes: 3 degrees or less beside 11 or more": (
            (c == 0) & np.isin(slope, FLAT),
            (c == 0) & np.isin(slope, STEEP),
        ),
        "the surveyors' own names: gley soils (7, 8) beside brown soils (5)": (
            np.char.startswith(sub, "7.") | np.char.startswith(sub, "8."),
            np.char.startswith(sub, "5."),
        ),
    }
    for name, (a, b) in checks.items():
        a, b = a & clear, b & clear
        gap = lambda q, a=a, b=b: 100 * (wet[q][a[q]].mean() - wet[q][b[q]].mean())  # noqa: E731
        print(
            f"  {name}: {100 * wet[a].mean():.0f} % of {a.sum()} and {100 * wet[b].mean():.0f} % of {b.sum()}; apart by {gap(np.arange(len(h))):.0f} points ("
            + "; ".join(
                "{:.0f} to {:.0f}".format(*bh.spread(v, gap, rng))
                for v in blocks.values()
            )
            + ")"
        )
    for far in FAR:
        for w in ways:
            if far == 40 and w != "by the rule":
                continue
            print(f"to {far} cm, {w}; ranges by blocks of 5, 10 and 20 km")
            for n in ("Wales", "England"):
                print(f"  {n}")
                for k, name in enumerate(BARE):
                    line(name, kind[w, far], (nation == n) & (c == k), blocks, rng)
                    line(
                        f"{name}, rough grazing and heath",
                        kind[w, far],
                        (nation == n) & (c == k) & moor,
                        blocks,
                        rng,
                    )
    print(
        "BARE HOLES THAT CAN BE TOLD, to 70 cm: grey, grey over bright, brown or spotted; doubts put to either side"
    )
    for n in ("Wales", "England"):
        for name, more in (("all", every), ("rough grazing and heath", moor)):
            q = (nation == n) & (c == 0) & more
            if (q & clear).sum() < 10:
                print(f"  {n}, {name}: {(q & clear).sum()}, too few")
                continue
            i = np.flatnonzero(q & clear)
            say = {
                text: (np.isin(main[i], of))
                for text, of in (
                    ("grey", (GREY,)),
                    ("grey over bright", (TOP,)),
                    ("brown or spotted", (BROWN, PART)),
                )
            }
            out = [
                f"{t} {100 * v.mean():.0f} % ("
                + "; ".join(
                    "{:.0f} to {:.0f}".format(
                        *(100 * bh.spread(b[i], lambda j, v=v: v[j].mean(), rng))
                    )
                    for b in blocks.values()
                )
                + ")"
                for t, v in say.items()
            ]
            low, high = (
                100 * (q & (main == GREY)).sum() / q.sum(),
                100 * (q & np.isin(main, (GREY, DOUBT, UNTOLD))).sum() / q.sum(),
            )
            print(
                f"  {n}, {name}: {len(i)} of {q.sum()} told: "
                + ", ".join(out)
                + f"; grey between {low:.0f} and {high:.0f} % of all whichever way the doubts fall"
            )
    print(
        "what bare holes in doubt are:",
        Counter(
            "rock"
            if ROCK.search(
                " ".join(str(r["STONE_TYPE"]) for r in layers[i]).lower()
                + str(site[i]["ROCKTYPE"]).lower()
            )
            else "no grey rock named"
            for i in np.flatnonzero((c == 0) & (main == DOUBT))
        ),
    )
    print("WOLD AT THE SAME HOLES, wet log less brown or spotted log")
    for name, v in water(paths, h, at, land).items():
        for n, on in (
            ("both", every),
            ("Wales", nation == "Wales"),
            ("England", nation == "England"),
        ):
            for who, more in (("all", every), ("bare", c == 0)):
                q = np.flatnonzero(on & more & clear)
                w = np.isin(main, (GREY,))
                b = np.isin(main, (BROWN, PART))
                if min(w[q].sum(), b[q].sum()) < 10:
                    print(
                        f"  {name}, {n}, {who}: {w[q].sum()} and {b[q].sum()} holes, too few"
                    )
                    continue

                def gap(j, q=q, v=v, w=w, b=b):
                    return v[q[j]][w[q[j]]].mean() - v[q[j]][b[q[j]]].mean()

                print(
                    f"  {name}, {n}, {who}: grey {v[q][w[q]].mean():.0f} ({w[q].sum()}), brown {v[q][b[q]].mean():.0f} ({b[q].sum()}); {gap(np.arange(len(q))):+.0f} ("
                    + "; ".join(
                        "{:+.0f} to {:+.0f}".format(*bh.spread(t[q], gap, rng))
                        for t in blocks.values()
                    )
                    + ")"
                )


def split(paths, landis, land):
    """Added after `look`: what "grey over bright" is made of, the check with each grey class alone, colours that could not be read, and the grid pits, sited by rule."""
    rng = np.random.default_rng(1502)
    h, c, layers, site, _ = holes(paths, landis, land)
    nation, slope = (np.array([a[k] for a in h]) for k in ("nation", "slope"))
    ten, sub = (
        cw.ground([(0, a["x"], a["y"]) for a in h], 10),
        np.array([str(r["SUBGROUP"] or "none named") for r in site]),
    )
    main = np.array([hole(a, b, 70) for a, b in zip(layers, site, strict=True)])
    every = [r for v in layers for r in v if "peat" not in (r["TEXTURE"] or "").lower()]
    lost = [
        r for r in every if r["MATRIX_COLOUR"] and munsell(r["MATRIX_COLOUR"]) is None
    ]
    print(f"mineral layers {len(every)}, colour written and not read {len(lost)}")

    def rusty(v):
        """Rust of 2 % or more in a grey or pale layer under the topsoil."""
        foot = max(
            (r["LOWER_DEPTH"] for r in v if "peat" in (r["TEXTURE"] or "").lower()),
            default=0,
        )
        mine = sorted(
            (
                r
                for r in v
                if "peat" not in (r["TEXTURE"] or "").lower()
                and r["UPPER_DEPTH"] >= foot
            ),
            key=lambda r: r["UPPER_DEPTH"],
        )
        return any(
            layer(r, True, "none") == "rusty grey" for r in (mine if foot else mine[1:])
        )

    rust = np.array([rusty(v) for v in layers])
    named = [NAMES.get(v[0]) or NAMES.get(v[:3], "other") for v in sub]
    named = np.array(named, object)
    for n in ("Wales", "England"):
        q = (nation == n) & (c == 0)
        for k in (GREY, TOP, BROWN):
            w = q & (main == k)
            print(
                f"  {n}, bare, {k}: {w.sum()} holes, with rust {(w & rust).sum()}; surveyors' names {dict(Counter(named[w]).most_common())}"
            )
        told = q & ~np.isin(main, (DOUBT, UNTOLD))
        i = np.flatnonzero(told)
        for text, v in (
            (
                "grey, or a rusty grey top over bright",
                (main == GREY) | ((main == TOP) & rust),
            ),
            ("bleached top without rust over bright", (main == TOP) & ~rust),
        ):
            lo, hi = bh.spread(ten[i], lambda j, v=v, i=i: v[i[j]].mean(), rng)
            print(
                f"  {n}, bare, told: {text} {100 * v[i].mean():.0f} % ({100 * lo:.0f} to {100 * hi:.0f})"
            )
    clear = ~np.isin(main, (DOUBT, UNTOLD))
    for text, v in (
        ("grey alone", main == GREY),
        ("grey over bright alone", main == TOP),
    ):
        a, b, f = (
            100 * v[q & clear].mean()
            for q in (
                c == 2,
                (c == 0) & np.isin(slope, STEEP),
                (c == 0) & np.isin(slope, FLAT),
            )
        )
        print(
            f"  check, {text}: under deep peat {a:.0f} %, bare and steep {b:.0f}, bare and flat {f:.0f}"
        )
    with contextlib.redirect_stdout(io.StringIO()):
        of = cw.squares(paths, land)
    pits = {n: {a[0]: a for a in cw.places(landis, "NSI", v)} for n, v in of.items()}
    field = {
        "MATRIX_COLOUR": "MATRIX_COL",
        "MOTTLE_ABUND": "MOT1_ABUND",
        "MOTTLE_COLOUR": "MOT1_COL",
        "SUB_MOTTLE_ABUND": "MOT2_ABUND",
        "SUB_MOTTLE_COLOUR": "MOT2_COL",
        "UPPER_DEPTH": "UPPERDEPTH",
        "LOWER_DEPTH": "LOWERDEPTH",
        "TEXTURE": "TEXTURE",
        "STONE_TYPE": "STONE_TYPE",
    }
    dug = {k: [] for v in pits.values() for k in v}
    for r in hill_peat.rows(landis, "NSIprofile", "build"):
        if (
            r["NSI_ID"] in dug
            and r["UPPERDEPTH"] is not None
            and r["LOWERDEPTH"] is not None
        ):
            dug[r["NSI_ID"]].append({a: r[b] for a, b in field.items()})
    rocks = {
        r["NSI_ID"]: r
        for r in hill_peat.rows(landis, "NSIsite", "build")
        if r["NSI_ID"] in dug
    }
    print(
        "grid pits on the same cold hills, bare (under 10 cm of peat and no peat soil named), told and not judged"
    )
    for n, v in pits.items():
        cm = {
            k: sum(
                r["LOWER_DEPTH"] - r["UPPER_DEPTH"]
                for r in dug[k]
                if "peat" in (r["TEXTURE"] or "").lower()
            )
            for k in v
        }
        bare = [k for k in v if dug[k] and cm[k] < 10 and not v[k][7]]
        unread = sum(munsell(r["MATRIX_COLOUR"]) is None for k in bare for r in dug[k])
        print(
            f"  {n}: {len(bare)} bare of {len(v)}: {dict(Counter(hole(dug[k], rocks[k], 70) for k in bare))}; layers with no colour read {unread} of {sum(len(dug[k]) for k in bare)}; mottle words {dict(Counter(r['MOTTLE_ABUND'] for k in bare for r in dug[k]))}"
        )


if __name__ == "__main__":
    a = sys.argv[1:]
    {"count": count, "look": look, "split": split}[a[10]](a[:10], *a[11:13])
