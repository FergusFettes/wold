"""2.5 How deep the peat is where there is some, against England's peat probes (experiments/peat_depth.yaml)."""

import os
from pathlib import Path

import numpy as np

from wold.engine.site import peat_depth
from wold.store import fetch, load_manifest

STORE = Path(os.environ.get("WOLD_GB_STORE", Path(__file__).parents[1] / "out/gb-d2f7cd1/natural"))
CHECK = dict(
    id="2.5", mark="middle error under a factor of 2, and under that of one depth for all", data=["checks/data/peat_depth.npz", "a 1 km cut of Britain"],
    licence="Open Government Licence v3: Natural England, EPM Peat Depth Survey v1", kind="split", parts=["build", "test"],
    expected="passes by a little: a factor of 1.65 against 1.79 (experiments/peat_depth.yaml)", levels=["full"], minutes=1,
)
PARTS, THIN = {"build": 1, "test": 2}, 0.1


def middle(v, w):
    o = np.argsort(v)
    return float(v[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])


def run(level, data):
    d, f, m = np.load(data.file("peat_depth.npz")), fetch([0, 0, 660_000, 1_230_000], "open", STORE).fields, load_manifest(STORE, "open")

    def take(part):
        on = (d["part"] == PARTS[part]) & (d["depth"] >= THIN)
        r, c = 1229 - (d["y"][on] // 1000).astype(int), (d["x"][on] // 1000).astype(int)
        _, which, n = np.unique(r * 1000 + c, return_inverse=True, return_counts=True)  # one vote for each square kilometre
        return d["depth"][on], 1 / n[which], ~d["bottom"][on], f["elevation"][r, c], np.nan_to_num(f["superficial_class"][r, c])

    z, w, short, high, cover = take(data.part)
    says = peat_depth(high, cover == m["fields"]["superficial_class"]["enum"].index("peat"))
    off = lambda a: np.where(short & (a >= z), 1.0, np.exp(np.abs(np.log(a / z))))  # noqa: E731
    one = middle(*take("build")[:2])
    value, easy, low = middle(off(says), w), middle(off(np.full(len(z), one)), w), high < 10
    return dict(value=value, unit="times too deep or too thin, middle", better="lower", n=len(z), baseline=easy, passed=value < 2 and value < easy,
                parts={"error_m": middle(np.where(short & (says >= z), 0, np.abs(says - z)), w), "low_ground": middle(off(says)[low], w[low]), "within_a_factor_of_2": float(np.average(off(says) < 2, weights=w))},
                note="where there is any peat, not whether there is; most probes are thin organic soil, and few squares are deep bog or fen")
