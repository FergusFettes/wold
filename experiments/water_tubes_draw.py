"""The pictures of docs/water-tubes.md, as plain SVG on their own pale ground, so that they read on a light page and a dark one. The years of readings are invented (water_tubes.py).

uv run python experiments/water_tubes_draw.py STORE TO_FOLDER"""

import csv
import sys
from pathlib import Path

import digital_twin as twin
import numpy as np
import water_tubes as w

INK, SOFT, PAPER, SOIL, TIGHT, DEEP, WATER, RED, GREEN = "#1d1d1b", "#5c5a55", "#fbf8f1", "#d9c4a0", "#7d6448", "#c9c6bf", "#2f7fc4", "#c2452d", "#4c7a3a"


class Page:
    def __init__(self, wide, high, title, say):
        self.wide, self.high = wide, high
        self.out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide} {high}" width="{wide}" height="{high}" role="img" aria-label="{say}" font-family="Helvetica, Arial, sans-serif">', f"<title>{title}</title>"]
        self.box(0, 0, wide, high, PAPER)

    def box(self, x, y, a, b, fill, line="none", thick=1, more=""):
        self.out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{a:.1f}" height="{b:.1f}" fill="{fill}" stroke="{line}" stroke-width="{thick}" {more}/>')

    def text(self, x, y, say, size=15, fill=INK, at="start", bold=False):
        for k, part in enumerate(say.split("\n")):
            self.out.append(f'<text x="{x:.1f}" y="{y + k * size * 1.3:.1f}" font-size="{size}" fill="{fill}" text-anchor="{at}"{" font-weight=" + chr(34) + "bold" + chr(34) if bold else ""}>{part}</text>')

    def line(self, points, colour=INK, thick=2, dash="", arrow=False, fill="none"):
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.out.append(f'<polyline points="{d}" fill="{fill}" stroke="{colour}" stroke-width="{thick}" stroke-linejoin="round"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')
        if arrow:
            (a, b), (x, y) = points[-2:]
            n = np.hypot(x - a, y - b)
            u, v = (x - a) / n, (y - b) / n
            self.shape([(x + 4 * u, y + 4 * v), (x - 9 * u - 6 * v, y - 9 * v + 6 * u), (x - 9 * u + 6 * v, y - 9 * v - 6 * u)], colour)

    def shape(self, points, fill, more=""):
        self.out.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="{fill}" {more}/>')

    def tube(self, x, top, foot, open_from, level=None, wide=16, clay=None):
        """A tube from `top` to `foot`, holed below `open_from`, with water to `level`; `clay`: the seal, from and to."""
        if clay:
            self.box(x - wide / 2 - 7, clay[0], wide + 14, clay[1] - clay[0], "#3b3a38")
        self.box(x - wide / 2, top, wide, foot - top, "#ffffff", INK, 2)
        if level is not None and level < foot:
            self.box(x - wide / 2 + 1.5, level, wide - 3, foot - level - 1, WATER)
        for y in np.arange(open_from + 4, foot - 2, 8):
            for side in (-1, 1):
                self.line([(x + side * wide / 2 - 3, y), (x + side * wide / 2 + 3, y)], INK, 2)

    def save(self, path):
        path.write_text("\n".join([*self.out, "</svg>"]) + "\n")


def held(to):
    p = Page(960, 560, "Held from above, or wet from below", "Two holes side by side. Left, rain stands on a tight layer: water in the short tube, little in the long one. Right, water pushes up from below: the long tube is as full as the short one.")
    p.text(30, 40, "Is the soil held wet from above, or fed from below?", 22, bold=True)
    for k, (name, sub) in enumerate((("Held from above", "rain stands on a tight layer"), ("Fed from below", "ground water pushes up"))):
        x = 30 + 460 * k
        p.text(x, 78, name, 18, bold=True)
        p.text(x, 99, sub, 15, SOFT)
        p.box(x, 170, 440, 120, SOIL)
        p.box(x, 290, 440, 45, TIGHT)
        p.box(x, 335, 440, 105, DEEP)
        p.box(x, 205, 440, 85, WATER, more='opacity="0.35"')
        p.box(x, 335 if k else 412, 440, 105 if k else 28, WATER, more='opacity="0.35"')
        p.tube(x + 130, 135, 284, 225, 205)
        p.tube(x + 260, 135, 425, 390, 196 if k else 412, clay=(290, 380))
        p.text(x + 130, 125, "short tube", 14, at="middle")
        p.text(x + 260, 125, "long tube, sealed", 14, at="middle")
        for y, say, c in ((190, "soil", INK), (317, "tight layer", "#ffffff"), (358, "ground below", INK)):
            p.text(x + 430, y, say, 14, c, "end")
        for at in (50, 195, 315):
            if k:
                p.line([(x + at, 428), (x + at, 352)], WATER, 3, arrow=True)
            else:
                p.line([(x + at, 236), (x + at, 276)], WATER, 3, arrow=True)
    p.text(30, 474, "Short tube: water in it.\nLong tube: dry, or water well under the layer.", 16)
    p.text(490, 474, "Short tube: water in it.\nLong tube: water over the layer, as high as in the short one\nor higher.", 16)
    p.text(30, 542, "If the seal leaks, the left hole reads like the right one. That is why each seal is tested.", 15, RED)
    p.save(to / "held-or-fed.svg")


def section(to):
    p = Page(960, 910, "How to make the two tubes", "A short tube and a long tube in section, with lengths.")
    p.text(30, 40, "The two tubes, cut open", 22, bold=True)
    p.text(30, 64, "Depths are an example, with a tight layer from 45 to 75 cm. Yours will differ.", 15, SOFT)
    top, cm = 250, 4.6
    y = lambda d: top + d * cm  # noqa: E731
    p.box(60, y(0), 620, y(45) - y(0), SOIL)
    p.box(60, y(45), 620, y(75) - y(45), TIGHT)
    p.box(60, y(75), 620, y(130) - y(75), DEEP)
    for d in range(0, 131, 10):
        p.line([(52, y(d)), (60, y(d))], SOFT, 1.5)
        p.text(48, y(d) + 5, f"{d}", 13, SOFT, "end")
    p.text(30, y(0) - 14, "cm down", 13, SOFT)
    hole = 58
    for x, foot, open_, sand, clay in ((240, 42, 15, 12, None), (500, 120, 105, 98, (45, 98))):  # noqa: B007
        p.box(x - hole / 2, y(0), hole, y(foot) - y(0), "#efe3c8")
        p.box(x - hole / 2, y(sand), hole, y(foot) - y(sand), "#f3d98b")
        p.box(x - hole / 2, y(0), hole, y(8) - y(0), "#3b3a38")
        if clay:
            p.box(x - hole / 2, y(clay[0]), hole, y(clay[1]) - y(clay[0]), "#3b3a38")
        p.tube(x, y(-25), y(foot), y(open_), None, 34)
        p.box(x - 22, y(-28), 44, 14, SOFT, INK, 1.5)
        p.text(x, y(-33), "short tube" if foot < 50 else "long tube", 17, at="middle", bold=True)
    lines = [((522, y(-26)), (720, 132), "loose cap with a small hole"), ((517, y(-12)), (720, 178), "25 cm of pipe above ground"), ((529, y(4)), (720, 226), "clay plug, 8 to 10 cm, domed"),
             ((529, y(22)), (720, 312), "the dug soil, put back in order\nand pressed down"), ((529, y(62)), (720, 450), "clay seal, 30 cm or more, right\nthrough the tight layer, wetted"), ((529, y(101)), (720, 660), "sharp sand round the holes"),
             ((517, y(113)), (720, 720), "short open end, 15 cm of holes,\nwrapped in cloth")]  # fmt: skip
    for a, b, say in lines:
        p.line([a, (b[0] - 8, b[1] - 5)], SOFT, 1.2)
        p.text(*b, say, 14)
    p.line([(240, y(43)), (240, y(50))], "#ffffff", 1.5)
    p.text(240, y(54), "the short tube stops 3 cm or more above\nthe tight layer: do not go into it", 14, "#ffffff", "middle")
    p.text(70, y(6), "soil", 14)
    p.text(70, y(72), "tight layer", 14, "#ffffff")
    p.text(70, y(82), "ground below", 14)
    p.line([(269, y(-6)), (471, y(-6))], INK, 1.5)
    p.text(370, y(-6) - 8, "1 m apart", 14, at="middle")
    p.text(30, 886, "Pipe: 32 or 40 mm waste pipe. Hole: about 7 cm. Holes in the pipe: 5 mm drill, four rows, one each 2 cm; or saw cuts.", 14, SOFT)
    p.save(to / "tubes-in-section.svg")


def floodplain(to):
    p = Page(960, 560, "A line of tubes across a floodplain", "River on the left, hill on the right, silt over gravel, three short tubes, one long one, and a mark at the river.")
    p.text(30, 40, "A line of tubes from the river to the foot of the hill", 22, bold=True)
    p.text(30, 64, "Heights are stretched. All tube tops are levelled to one mark, and the river is read to it too.", 15, SOFT)
    ground = [(150, 215), (600, 215), (720, 200), (930, 110)]
    p.shape([(150, 215), (600, 215), (720, 200), (930, 110), (930, 440), (30, 440), (30, 340), (100, 340)], DEEP)
    p.shape([(165, 215), (600, 215), (720, 200), (680, 300), (120, 300)], SOIL)
    p.shape([(108, 300), (680, 300), (740, 390), (60, 390)], "#e3d3a4")
    p.shape([(30, 285), (127, 285), (100, 340), (30, 340)], WATER)
    p.line(ground, INK, 2.5)
    levels = {"rain": [(165, 226), (420, 224), (690, 222)], "river": [(127, 285), (420, 283), (680, 281)], "hill": [(127, 285), (300, 262), (500, 240), (700, 218)]}
    for name, c, dash in (("rain", GREEN, "7 5"), ("river", WATER, ""), ("hill", RED, "2 5")):
        p.line(levels[name], c, 3.2, dash)
    for x, foot in ((205, 292), (420, 292), (640, 288)):
        p.tube(x, 185, foot, 235, None, 13)
    p.tube(452, 185, 350, 325, None, 13, clay=(270, 315))
    p.line([(70, 200), (70, 340)], INK, 4)
    p.text(70, 190, "river mark", 14, at="middle")
    for x, say in ((205, "1. near the bank"), (425, "2. half way, with a long tube"), (645, "3. by the hill")):
        p.text(x, 172, say, 14, at="middle")
    p.text(560, 270, "silt", 14)
    p.text(560, 350, "gravel", 14)
    p.text(845, 330, "hill", 15)
    y = 462
    for c, dash, say in ((GREEN, "7 5", "Its own rain: level near the surface in winter, no tie to the river. The long tube goes its own way."), (WATER, "", "The river: level near the river's, and moves with it at every tube."), (RED, "2 5", "The hill: highest by the hill, falling to the river, and over the river all year.")):
        p.line([(30, y - 5), (75, y - 5)], c, 3.2, dash)
        p.text(85, y, say, 15)
        y += 27
    p.text(30, y + 2, "One rule in wold today: each floodplain lives on its own rain.", 15, SOFT)
    p.save(to / "floodplain-line.svg")


def year(to):
    """Four invented years, drawn from the model of water_tubes.py and picked as plain cases of each kind."""
    seed = w.PRACTICE
    g, sky = twin.ground(w.SPOTS, seed, "clean"), [twin.weather(s, seed) for s in range(w.SITES)]
    rows = {}
    for i in range(400):
        rain, pet, _ = sky[g["site"][i]]
        h, u, _ = twin.hill(rain, pet, *(g[k][i] for k in ("tan", "long", "cell", "d", "b", "side", "fade", "sy", "hold", "seep", "drip", "bypass", "gather", "thick2", "t2", "s2", "leaks", "feed")))
        noon = w.YEAR * 24 + 12
        d = g["d"][i]
        a, b = np.where(h[noon] > 0.002, d - h[noon], np.nan), d - u[noon]
        wet = np.isfinite(a)
        if "held" not in rows and 0.4 < wet.mean() < 0.75 and 0.45 < d < 0.6 and np.nanmin(a) < 0.15 and np.min(b) > d + 0.35:
            rows["held"] = (a, np.where(b > 1.4, np.nan, b), d)
        if "fed" not in rows and wet.mean() > 0.6 and 0.45 < d < 0.6 and np.mean(b[wet] < d) > 0.95 and np.ptp(b) > 0.25:
            rows["fed"] = (a, np.where(b > 1.4, np.nan, b), d)
        if len(rows) == 2:
            break
    v, sky = w.valleys(w.PLAINS, seed), [twin.weather(s, seed) for s in range(w.SITES)]
    for i in range(w.PLAINS):
        name = ("rain", "river", "hill")[v["kind"][i]]
        if name in rows or name == "hill" or not 0.7 < v["low"][i] < 1.2 or not 700 < v["rain"][i] < 1000 or v["ks"][i] < 0.02:
            continue
        rain, pet, _ = sky[v["site"][i]]
        rain = rain.reshape(-1, 24).sum(1)
        h, H, river = w.plain(rain * v["rain"][i] / rain.mean() / 365, pet * v["pet"][i] / pet.mean() / 365, *(v[k][i] for k in ("long", "silt", "ks", "sy", "hold", "T", "low", "swing", "slow", "up", "wait")), v["kind"][i] > 0)
        rows[name] = (-h[w.YEAR, 15], -river[w.YEAR], None)
    p = Page(960, 800, "What a year of readings can look like", "Four small charts of water level through a year, one for each case.")
    p.text(30, 40, "What a year of readings can look like", 22, bold=True)
    p.text(30, 64, "Invented years from a computer model, not measurements. Dots are a reading every four weeks.", 15, SOFT)
    cases = (("held", "Hillside, held from above", "short tube", "long tube"), ("fed", "Hillside, fed from below", "short tube", "long tube"), ("rain", "Floodplain living on its own rain", "short tube", "river"), ("river", "Floodplain tied to its river", "short tube", "river"))
    for k, (name, title, one, two) in enumerate(cases):
        x0, y0, a, b, deep = 75 + 465 * (k % 2), 130 + 340 * (k // 2), 390, 220, 1.4
        first, second, layer = rows[name]
        X, Y = (lambda t: x0 + a * t / 365), (lambda d: y0 + b * np.clip(d, -0.05, deep) / deep)  # noqa: B023
        p.text(x0, y0 - 18, title, 17, bold=True)
        p.box(x0, y0, a, b, "#ffffff", "#cfcabd")
        if layer:
            p.box(x0, Y(layer), a, Y(layer + 0.2) - Y(layer), TIGHT, more='opacity="0.45"')
            p.text(x0 + a - 6, Y(layer + 0.13), "tight layer", 13, INK, "end")
        for d in (0, 0.5, 1.0):
            p.line([(x0 - 5, Y(d)), (x0, Y(d))], SOFT, 1.2)
            p.text(x0 - 9, Y(d) + 5, f"{d:g} m", 13, SOFT, "end")
        for t, m in ((0, "Apr"), (91, "Jul"), (183, "Oct"), (275, "Jan")):
            p.text(X(t), y0 + b + 18, m, 13, SOFT)
        for level, c, dash in ((second, INK if layer else SOFT, "5 4"), (first, WATER, "")):
            run = []
            for t, d in enumerate([*level, np.nan]):
                if np.isfinite(d):
                    run.append((X(t), Y(d)))
                elif run:
                    p.line(run, c, 2.2 if not dash else 1.8, dash)
                    run = []
        for t in range(10, 365, 28):
            for level, c in ((second, INK if layer else SOFT), (first, WATER)):
                if np.isfinite(level[t]):
                    p.out.append(f'<circle cx="{X(t):.1f}" cy="{Y(level[t]):.1f}" r="4" fill="{c}" stroke="{PAPER}"/>')
        p.line([(x0, y0 + b + 38), (x0 + 28, y0 + b + 38)], WATER, 2.6)
        p.text(x0 + 34, y0 + b + 43, one, 14)
        p.line([(x0 + 150, y0 + b + 38), (x0 + 178, y0 + b + 38)], INK if layer else SOFT, 2, "5 4")
        p.text(x0 + 184, y0 + b + 43, two + (". No line: tube dry" if k == 0 else ""), 14)
    p.save(to / "a-year-of-readings.svg")


def places(store, to):
    from wold.store import fetch

    land = np.nan_to_num(fetch((0, 0, 660_000, 1_230_000), "open", store).fields["land_fraction"])
    p = Page(760, 1130, "Candidate squares for a national campaign", "Map of Britain with candidate squares for hillside pairs and floodplain lines, open and set aside.")
    X, Y = (lambda e: 20 + 0.95 * e), (lambda n: 1085 - 0.86 * n)
    for r in range(0, 1230, 10):
        for c in range(0, 660, 10):
            if land[r : r + 10, c : c + 10].mean() > 0.35:
                p.box(X(c), Y(1230 - r), 9.7, 8.8, "#dcd7ca")
    letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
    with open(Path(__file__).with_suffix("").parent / "water_tubes_places.csv") as h:
        for s in csv.DictReader(h):
            a, b = (letters.index(q) for q in s["square"][:2])
            e, n = ((a - 2) % 5 * 5 + b % 5) * 100 + int(s["square"][2:4]), (19 - a // 5 * 5 - b // 5) * 100 + int(s["square"][4:])
            c, shut = {"hill": RED, "plain": WATER}[s["campaign"]], s["use"] != "open"
            more = f'stroke="{c}" stroke-width="2.4" fill="{PAPER if shut else c}"'
            p.out.append(f'<circle cx="{X(e):.1f}" cy="{Y(n):.1f}" r="5.5" {more}/>' if s["campaign"] == "hill" else f'<rect x="{X(e) - 5:.1f}" y="{Y(n) - 5:.1f}" width="10" height="10" {more}/>')
    p.text(24, 36, "Where tubes would teach most", 22, bold=True)
    p.text(24, 60, "120 candidate squares of 1 km, from maps\nalone. Not yet seen on foot.", 14, SOFT)
    for k, (c, round_, shut, say) in enumerate(((RED, 1, 0, "hillside pairs"), (WATER, 0, 0, "floodplain lines"), (SOFT, 1, 1, "hollow: set aside as a test"))):
        y = 100 + 26 * k
        more = f'stroke="{c}" stroke-width="2.4" fill="{PAPER if shut else c}"'
        p.out.append(f'<circle cx="470" cy="{y - 5}" r="5.5" {more}/>' if round_ else f'<rect x="465" y="{y - 10}" width="10" height="10" {more}/>')
        p.text(486, y, say, 15)
    p.text(24, 1112, "Contains OS data (Crown copyright and database right). Ranked by how far wold's own rules disagree.", 12, SOFT)
    p.save(to / "national-squares.svg")


def valley(to):
    p = Page(960, 660, "A steep replanted valley: where the pairs go", "Plan of one valley side with six stations: two on the ridge, two on the slope and two at its foot.")
    p.text(30, 40, "A steep, replanted valley: where the tubes go", 22, bold=True)
    p.text(30, 64, "One side of the valley seen from above. A sketch, not a survey: the real spots are drawn by the rule in the text.", 15, SOFT)
    for y, high, fill, name, c in ((90, 120, "#e6e0d2", "gentle top, thin peat in places", INK), (210, 90, "#cfcabf", "steep rock and scree: no tubes", INK), (300, 130, SOIL, "slope on till", INK), (430, 90, "#cdb283", "gentle foot, hummocky till", INK), (520, 26, WATER, "burn", "#ffffff")):
        p.box(30, y, 900, high, fill)
        p.text(920, y + 18, name, 14, c, "end")
    p.box(60, 105, 400, 92, "#4a3a2c", more='rx="26"')
    p.text(80, 187, "thin peat", 14, "#ffffff")
    p.box(60, 312, 400, 196, GREEN, more='rx="26" opacity="0.45"')
    p.text(80, 498, "young wood", 14)
    for x, y, say, about in ((330, 145, "P", "peat"), (590, 145, "Q", "bare"), (330, 360, "W", "wood"), (590, 360, "O", "open"), (330, 465, "w", "wood"), (590, 465, "o", "open")):
        c = "#ffffff" if say == "P" else INK
        for k in (-1, 1):
            p.out.append(f'<circle cx="{x + 9 * k}" cy="{y}" r="6" fill="#ffffff" stroke="{INK}" stroke-width="2.5"/>')
        p.text(x + 26, y + 7, f"{say}  {about}", 17, c, bold=True)
        if say in "PQ":
            p.out.append(f'<circle cx="{x - 42}" cy="{y}" r="13" fill="none" stroke="{RED}" stroke-width="3.5"/>')
        if x < 400:
            p.line([(x + 100, y), (x + 238, y)], SOFT, 1.5, "4 4")
    p.text(30, 578, "Two dots: a short tube and a long one, 1 m apart. Red ring: a lidded ring through the peat, or in the bare soil.", 15)
    p.text(30, 602, "Each dashed line joins two places alike in height, slope and drift, 20 to 50 m apart, that differ in one thing.", 15)
    p.text(30, 626, "P and Q ask how fast water leaks under thin peat. W and O, w and o ask if the wood dries the ground.", 15)
    p.save(to / "valley-stations.svg")


if __name__ == "__main__":
    to = Path(sys.argv[2])
    to.mkdir(parents=True, exist_ok=True)
    held(to), section(to), floodplain(to), year(to), valley(to), places(sys.argv[1], to)
