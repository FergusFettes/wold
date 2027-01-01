"""The page of wold's peat beside landsim's, from peat_beside.py's figures.

uv run python experiments/peat_page.py FIGURES.json OUT.html"""

import json
import sys
from pathlib import Path

RUNS = {"warmth": "first run", "sun": "by sun", "level warmth": "corrected", "litter warmth": "litter mended", "sea warmth": "sea and roots"}
WHY = {
    "under 10 m, under 800 mm": "Fenland and other low coasts. landsim’s part is half given: its ground there is dug by the mapped thickness of silt and peat. Then it lets the sea and the ground water rise and pond. wold’s fens are counted apart, on floodplains only: none with the litter mended, and with the sea thin ones, 0.2 m, on a quarter of them.",
    "10 to 200 m, under 800 mm": "Both agree: hardly any.",
    "under 200 m, 800 to 1,200 mm": "wold holds water up wherever the ground cannot carry the spare rain away. landsim asks for rain 1.8 times the evaporation.",
    "under 200 m, wetter": "The same rule on wetter ground. In wold’s first runs litter stopped rotting once under water, so bogs ran deep; with that mended they are thin, and with roots about as deep as landsim’s.",
    "over 200 m, under 1,200 mm": "Drier hills: wold’s peat sheds water down its slope and stays thinner.",
    "over 200 m, 1,200 to 2,000 mm": "Nearly the same ground. wold’s peat loses water down the slope, landsim’s does not. With litter rotting under water, a tenth of landsim’s depth; with roots, under half.",
    "over 200 m, wetter": "Steep wet hills. landsim lets no peat start on ground steeper than its limit; wold only slows it.",
}


def pct(v):
    return f"{100 * v:.0f} %"


def main(figures: str, out: str) -> None:
    d = json.loads(Path(figures).read_text())
    arms, now, score = d["arms"], d["table"][-1], d["scores"]
    last = [a for a in arms if a != "sun"][-1]
    s, old = score[last]["wold's bogs"], score[last]["landsim's peat"]
    wet = score[last]["the wettest squares, as many as wold's bogs"]
    lede = (f"wold’s bogs cover {pct(now[last][0])} of the land today, {now[last][1]:.1f} m deep in the middle; landsim’s peat {pct(now['landsim'][0])}, {now['landsim'][1]:.1f} m. "
            f"Against the peat maps wold finds {pct(s[0])} of the peat and is right on {pct(s[1])}; landsim {pct(old[0])} and {pct(old[1])}. As many of the wettest squares would give {pct(wet[0])} and {pct(wet[1])}"
            + (", so where the bogs lie is mostly the rain." if wet[0] >= s[0] else ", so wold’s own water adds a little to what rain alone tells."))
    d["headline"] = last
    rows = "".join(
        f"<tr><td>{n[0].upper() + n[1:]}</td><td>{next(iter(v.values()))[0]:,}</td><td>{pct(v[last][3])} · {v[last][4]:.1f} m</td>"
        + "".join(f"<td>{pct(v[a][1])} · {v[a][2]:.1f} m</td>" if v[a][1] >= 0.005 else "<td>0 %</td>" for a in arms if a != "sun") + f"<td class=why>{WHY[n]}</td></tr>"
        for n, v in d["where"].items())
    where = "<table><tr><th>Land, by height and yearly rain</th><th>km²</th><th>landsim</th>" + "".join(f"<th>{"wold, " if a == arms[0] else ""}{RUNS[a]}</th>" for a in arms if a != "sun") + f"<th style='text-align:left'>What does it</th></tr>{rows}</table>"
    ways = [("landsim, half given in the lowlands", score[last]["landsim's peat"]), ("the wettest squares, as many as landsim’s", score[last]["the wettest squares, as many as landsim's peat"])]
    for a in arms:
        ways += [(f"wold, {RUNS[a]}", score[a]["wold's bogs"]), ("the wettest squares, as many as wold’s", score[a]["the wettest squares, as many as wold's bogs"])]
    rulers = ("<table><tr><th>Against the peat maps</th><th>finds</th><th>right</th><th>landsim’s ruler: finds</th><th>right</th></tr>"
              + "".join(f"<tr><td>{n}</td>" + "".join(f"<td>{pct(x)}</td>" for x in v) + "</tr>" for n, v in ways) + "</table>")
    faults = "<ul>" + "".join(f"<li>{t}</li>" for t in [
        f"<b>Bogs start too early.</b> Half of wold’s begin within {11700 - d['begun'][last][1]:.0f} years of the start, landsim’s within {11700 - d['begun']['landsim'][1]:.0f}. Dated peat across Britain starts over thousands of years.",
        f"<b>First run: too thin by a sixth, and too deep on flat wet ground.</b> The water was read at its driest moment of each step, which the corrected run mends. Litter did not go on rotting under water, so flat wet ground grew 5 to 20 m, and {d['deepest']['warmth']:.0f} m in the deepest square.",
        "<b>Litter mended: hills nearer the probes, fens gone.</b> Hill bogs are 0.2 m deep in the middle, at the thin end of what probes find. The dry east loses its fens: all litter is laid on the surface, where sedges put four fifths of theirs under ground as roots.",
        "<b>Sea and roots: some fens back, hills too deep again.</b> The sea’s rise wets the low rivers’ plains, and fens begin there about 1,600 years ago, thousands of years late, and stay thin. Roots under ground make hill bogs 1.1 m deep in the middle, where probes find 0.2 to 0.8; nothing cuts, burns or washes them.",
        "<b>Wet hills are on the old evaporation</b> in the default run: too little is lost there. The run by sun, damp and wind is the other choice.",
        "<b>Fens lie where today’s floodplains are: that is given, not found,</b> and nothing is scored with it. Until the last run each was also given 10 mm of ground water a month, so in the first runs nearly every floodplain grows a fen, in dry country too. The run with the sea gives none.",
        "<b>Not in wold:</b> the land lost to the sea, silt laid inland, lakes, trees, fire, cutting and draining, Ireland. landsim’s Ireland is drawn and not scored.",
        "<b>landsim’s start is not blind.</b> Its old ground is today’s less the mapped thickness of silt and peat laid since, so its deep peat in Fenland fills a hole dug from the geological map. wold starts on today’s ground.",
    ]) + "</ul>"
    how = ("<p>Both models grow their peat, from bare ground 11,700 years ago; neither copies it from a map of peat. wold takes one flat piece of ground a square kilometre, its rock, slope and today’s rivers; the climate of each "
           "thousand years; and works the water of twenty sampled years a century, twenty steps a month. The peat maps are used here on 45 % of the country, the part kept for building. A square is mapped as peat where half of it is; "
           "landsim’s own ruler takes a quarter of a square and lets a neighbour count, which flatters everyone.</p>" + f"<div class=scroll>{rulers}</div>"
           + "<p class=soft>Peat maps: Natural England 2025, NatureScot (Carbon and Peatland 2016, James Hutton Institute), and Peatlands of Wales, Welsh Government 2022 (© Crown copyright; soils data © Cranfield University (NSRI) and for the Controller of HMSO 2020; contains OS data © Crown copyright and database right 2020, Natural Resources Wales information © Natural Resources Wales and Database Right, and data from BGS © UKRI), all Open Government Licence v3. Climate through time: Beyer, Krapp and Manica 2020 (doi 10.5281/zenodo.7062281), CC BY 4.0.</p>")
    page = Path(__file__).with_name("pages") / "peat.html"
    text = page.read_text()
    for k, v in {"__LEDE__": lede, "__FAULTS__": faults, "__WHERE__": where, "__HOW__": how, "__DATA__": json.dumps({k: d[k] for k in ("ages", "arms", "headline", "frames", "table", "shape", "step")})}.items():
        assert text.count(k) == 1, k
        text = text.replace(k, v)
    Path(out).write_text(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
