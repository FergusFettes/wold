"""wold's peat beside landsim's run50: figures by thousand years, and the frames of the page (peat_nation.yaml).

uv run --with zarr --with pillow python experiments/peat_beside.py WOLD.npz RUN50.zarr STORE OUT.json [NAME=MORE.npz ...]

The evaporations of a run given a name are shown as "NAME warmth" and so on."""

import base64
import io
import json
import sys

import numpy as np
import zarr
from bog_growth import BRITAIN
from PIL import Image
from scipy.ndimage import binary_dilation
from wet_ground import ROOT

from wold.store import fetch

AGES = [*range(11000, -1, -1000)]
SHAPE, WEST, TOP = (1230, 660), 250, 10  # wold's grid, and where its corner lies in landsim's
DEEP, STEP = 0.10, 0.05  # m, peat that counts; m a grey level
SEA = 255


def picture(depth, land):
    """A grey picture: 0 no peat, 1 to 254 depth in STEP, 255 not land."""
    v = np.where(land, np.clip(np.ceil(np.nan_to_num(depth) / STEP - 1e-6), 0, 254), SEA).astype("u1")
    b = io.BytesIO()
    Image.fromarray(v).save(b, "PNG", optimize=True)
    return base64.b64encode(b.getvalue()).decode()


def ruler(named, percent, least, reach):
    """Share of the mapped squares found, and of the named ones right: a square is mapped with `least` percent of peat, and one within `reach` squares will do."""
    mapped = percent >= least
    wide = lambda a: binary_dilation(a, iterations=reach) if reach else a  # noqa: E731
    return float((wide(named) & mapped).sum() / mapped.sum()), float((named & wide(mapped)).sum() / max(named.sum(), 1))


def runs(first: str, more: tuple[str, ...]) -> dict:
    """The arms of one run, or of several side by side."""
    z = dict(np.load(first))
    for one in more:
        name, path = one.split("=", 1)
        y = np.load(path)
        assert np.array_equal(z["at"], y["at"]) and np.array_equal(z["age"], y["age"])
        z |= {"arms": [*z["arms"], *(f"{name} {a}" for a in y["arms"])]} | {k: np.concatenate([z[k], y[k]], 1) for k in ("bog", "fen")}
    return z


def main(run: str, old: str, store: str, out: str, *more: str) -> None:
    z, g = runs(run, more), zarr.open_group(old, mode="r")
    at, f = z["at"], fetch(BRITAIN, "open", store).fields
    now = np.zeros(SHAPE, bool)
    now[at[:, 0], at[:, 1]] = True
    rows, cols = slice(TOP, TOP + SHAPE[0]), slice(WEST, WEST + SHAPE[1])
    years, ages = list(g.attrs["years_bp"]), list(z["age"])
    lay = lambda v: (lambda a: (a.__setitem__((at[:, 0], at[:, 1]), v), a)[1])(np.zeros(SHAPE, "f4"))  # noqa: E731
    plain, frames, table = z["floodplain"], {}, []
    for age in AGES:
        i, j = years.index(age), ages.index(age)
        sea = g["wetland_type"][i][rows, cols] == SEA
        ls = np.where(sea, 0, g["peat_depth"][i][rows, cols] / 100)
        frames[age] = {"landsim": picture(ls, ~sea)}
        both = now & ~sea
        line = {"age": age, "landsim": [float((ls[both] >= DEEP).mean()), float(np.median(ls[both][ls[both] >= DEEP]) if (ls[both] >= DEEP).any() else 0), float(ls[both].sum() / 1000)]}
        for a, arm in enumerate(z["arms"]):
            bog, fen = z["bog"][j, a] / 100, z["fen"][j, a] / 100
            frames[age] |= {f"{arm} bog": picture(lay(bog), now), f"{arm} fen": picture(lay(np.where(bog >= DEEP, 0, fen)), now)}
            on = bog >= DEEP
            line[str(arm)] = [float(on.mean()), float(np.median(bog[on]) if on.any() else 0), float(bog.sum() / 1000), float((fen >= DEEP)[plain > 0.01].mean()), float((plain * fen).sum() / 1000)]
        table.append(line)
        print(line)
    i = years.index(0)
    old_now, kind = g["peat_depth"][i][rows, cols][at[:, 0], at[:, 1]] / 100, g["wetland_type"][i][rows, cols][at[:, 0], at[:, 1]]
    ok, rain, high, slope = kind != SEA, f["pr"][at[:, 0], at[:, 1]].sum(-1), f["elevation"][at[:, 0], at[:, 1]], f["slope"][at[:, 0], at[:, 1]]
    m = np.load(ROOT / "checks/data/peat_map.npz")
    where, scores = {}, {}
    for a, arm in enumerate(z["arms"]):
        bog, fen = z["bog"][-1, a] / 100, z["fen"][-1, a] / 100
        new = np.where(bog >= DEEP, bog, 0)
        print(f"\n{arm}: squares of peat, both {np.mean((new >= DEEP) & (old_now >= DEEP) & ok):.1%}, wold alone {np.mean((new >= DEEP) & (old_now < DEEP) & ok):.1%}, landsim alone {np.mean((new < DEEP) & (old_now >= DEEP) & ok):.1%}; likeness of depth where both {np.corrcoef(new[(new >= DEEP) & (old_now >= DEEP)], old_now[(new >= DEEP) & (old_now >= DEEP)])[0, 1]:.2f}")
        for name, s in {"under 10 m, under 800 mm": (high < 10) & (rain < 800), "10 to 200 m, under 800 mm": (high >= 10) & (high < 200) & (rain < 800), "under 200 m, 800 to 1,200 mm": (high < 200) & (rain >= 800) & (rain < 1200), "under 200 m, wetter": (high < 200) & (rain >= 1200),
                        "over 200 m, under 1,200 mm": (high >= 200) & (rain < 1200), "over 200 m, 1,200 to 2,000 mm": (high >= 200) & (rain >= 1200) & (rain < 2000), "over 200 m, wetter": (high >= 200) & (rain >= 2000)}.items():
            s = s & ok
            row = [int(s.sum()), float((new[s] >= DEEP).mean()), float(np.median(new[s][new[s] >= DEEP]) if (new[s] >= DEEP).any() else 0), float((old_now[s] >= DEEP).mean()), float(np.median(old_now[s][old_now[s] >= DEEP]) if (old_now[s] >= DEEP).any() else 0), float(np.median(slope[s])), float((fen[s][plain[s] > 0.01] >= DEEP).mean()) if (plain[s] > 0.01).any() else 0.0]
            where.setdefault(name, {})[str(arm)] = row
            print(f"  {name:30s} {row[0]:7,d} squares: wold {row[1]:.0%}, {row[2]:.2f} m; landsim {row[3]:.0%}, {row[4]:.2f} m; slope {row[5]:.1f}; fen peat on {row[6]:.0%} of squares with floodplain")
        built = (m["part"][at[:, 0], at[:, 1]] == 1) & ok
        spare = rain - f["pet"][at[:, 0], at[:, 1]].sum(-1)
        most = lambda n: built & (spare >= np.sort(spare[built])[-n])  # noqa: E731
        ways = {"wold's bogs": new >= DEEP, "landsim's peat": old_now >= DEEP}
        ways |= {f"the wettest squares, as many as {k}": most(int((v & built).sum())) for k, v in ways.items()}
        scores.setdefault(str(arm), {})
        for name, v in ways.items():
            out_ = [*ruler(lay(v & built) > 0, lay(m["percent"][at[:, 0], at[:, 1]] * built), 50, 0), *ruler(lay(v & built) > 0, lay(m["percent"][at[:, 0], at[:, 1]] * built), 25, 1)]
            scores[str(arm)][name] = out_
            print(f"  peat maps, build squares: {name}: finds {out_[0]:.0%}, right {out_[1]:.0%}; on landsim's ruler {out_[2]:.0%} and {out_[3]:.0%}")
    begun = lambda v: np.where((v >= DEEP).any(0), np.array(ages)[(v >= DEEP).argmax(0)], -1)  # noqa: E731
    first = {str(arm): begun(z["bog"][:, a] / 100) for a, arm in enumerate(z["arms"])}
    old_all = np.stack([g["peat_depth"][years.index(y)][rows, cols][at[:, 0], at[:, 1]] / 100 for y in ages])
    first["landsim"] = begun(old_all)
    print("\nhow long ago peat first reached 0.1 m, tenths of the squares that ever do:", {k: np.percentile(v[v >= 0], [90, 50, 10]).tolist() for k, v in first.items()})
    json.dump({"ages": AGES, "arms": [str(a) for a in z["arms"]], "frames": frames, "table": table, "where": where, "scores": scores, "begun": {k: np.percentile(v[v >= 0], [90, 50, 10]).tolist() for k, v in first.items()}, "deepest": {str(arm): float(max(z["bog"][-1, a].max(), z["fen"][-1, a].max()) / 100) for a, arm in enumerate(z["arms"])}, "shape": SHAPE, "step": STEP}, open(out, "w"))


if __name__ == "__main__":
    main(*sys.argv[1:])
