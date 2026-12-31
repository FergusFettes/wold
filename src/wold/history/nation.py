"""wold's peat over all Britain, 11,700 years at 1 km: the files that `history.grown.Grown.read` takes, and what they are grown from (experiments/peat_nation.yaml).

wold peat prepare STORE LINES IN.npz [sun]     what the run reads, with no raw map in it; needs the raw maps. Which ground drains too slowly for its rain goes by the evaporation it is prepared for, warmth unless told; by
                                         the sun the file holds that one alone
wold peat sea STORE LINES IN.npz OUT.npz [FLOOR.npz]   IN with the sea behind the rivers, which the standard rules need. FLOOR, from experiments/fen_floor.py: on the ground as it was, given and
                                         never scored in the lowlands
wold peat climate IN.npz MODEL OUT.npz   IN under another of climate.MODELS; TraCE's in a folder of its own
wold peat run IN.npz OUT.npz PROCESSES STEPS [1 RULES]   bogs and fens"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..engine import Places
from ..grid import Grid
from ..settings import NAMED
from ..sources import Raw
from ..sources.climate import sunny
from ..sources.ground import SUPERFICIAL
from ..store import fetch
from .climate import Past, lattice
from .grown import ON_SILT, lowered
from .guard import BRITAIN
from .peat import RULES, START, bogs, fens
from .sea import Behind, behind, laid_since
from .start import places

BLOCK, FLOODPLAIN = 500, 2  # squares a process takes at once
ARMS = ["warmth", "sun"]
KEYS = ("area", "soil_depth", "height", "wetness", "to_channel", "slope", "tight", "texture")


def prepare(store: str, lines: str, out: str, evaporation: str = "warmth") -> None:
    if evaporation not in ARMS:
        raise ValueError(f"evaporation is one of {', '.join(ARMS)}, not {evaporation!r}")
    f, raw = fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    share = f["site_fraction[class]"]
    at = np.argwhere(np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["slope"]) & (share[..., 1:].sum(-1) > 0))
    p, k = places(store, at[:, 0], at[:, 1], lines)
    sun = sunny(raw, Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(f["elevation"].astype(float)))[at[:, 0], at[:, 1]]
    lost = ~np.isfinite(sun).all(-1)
    sun[lost] = k["pet"][lost]
    alone = {}
    if evaporation == "sun":
        (p, k), alone = places(store, at[:, 0], at[:, 1], lines, pet=sun), {"evaporation": "sun"}
        k["pet"] = sun
    np.savez_compressed(out, at=at, **{f"p_{n}": getattr(p, n) for n in KEYS}, **{f"k_{n}": v.astype("f4") for n, v in k.items()}, k_sun=sun.astype("f4"), **alone,
                        change=lattice(BRITAIN, raw), floodplain=np.nan_to_num(share[at[:, 0], at[:, 1], FLOODPLAIN]))
    print(f"{len(at):,} squares; {lost.sum()} without the grids of sun and wind take Thornthwaite's evaporation; floodplain on {(share[at[:, 0], at[:, 1], FLOODPLAIN] > 0.01).mean():.0%}")


def ground_before(fields, floor: str) -> np.ndarray:
    """How far (m) each square of the map lay under today's: the Fens by `floor` (fen_floor.py), other low ground by its drift."""
    old, fen = np.load(floor), np.full(fields["elevation"].shape, np.nan)
    fen[np.ix_(1229 - old["north"].astype(int) // 1000, old["east"].astype(int) // 1000)] = old["ground"]
    return laid_since(np.array(SUPERFICIAL)[np.nan_to_num(fields["superficial_class"]).astype(int)], fields["elevation"], fields["elevation"] - fen)


def sea(store: str, lines: str, path: str, out: str, floor: str = "") -> None:
    z, f = dict(np.load(path)), fetch(BRITAIN, "open", store).fields
    lower = ground_before(f, floor) if floor else np.zeros(f["elevation"].shape)
    b = behind(lines, Raw.default(download=False), z["at"], lower=lower)
    height = np.nan_to_num(f["height_over_stream[class]"][z["at"][:, 0], z["at"][:, 1], FLOODPLAIN])
    np.savez_compressed(out, **z, s_height=height.astype("f4"), s_lower=lower[z["at"][:, 0], z["at"][:, 1]].astype("f4"), **{f"s_{k}": v.astype("f4") for k, v in vars(b).items()})
    print(f"the sea reaches {np.mean(np.max([b(a) for a in range(0, START, 500)], 0) > 0):.0%} of squares at some time")


def climate(path: str, model: str, out: str) -> None:
    z = dict(np.load(path))
    was = np.stack([z.pop(k) for k in ("warm", "rain", "evap")]) if "warm" in z else z["change"]
    z["change"] = lattice(BRITAIN, Raw.default(download=False), model)
    np.savez_compressed(out, **z, climate=model)
    print(f"{model}: {len(z['change'][0])} dates; " + (f"off the old by {np.abs(was - z['change']).max():.1e} at most" if was.shape == z["change"].shape else "of another length"))


def take(z, s):
    """The ground and climate of squares `s`: Places, and `at(age)` giving climate by arm (warmth, sun), (2, places, 12)."""
    p = Places([str(i) for i in s], ["lower_slope"], bog=np.zeros(len(s), bool), plain_m=1000 * z["floodplain"][s], **{n: z[f"p_{n}"][s] for n in KEYS})
    now = {"tas": z["k_tas"][s].astype(float), "pr": z["k_pr"][s].astype(float), "pet": np.stack([z["k_pet"][s], z["k_sun"][s]]).astype(float)}
    change = z["change"] if "change" in z else np.stack([z["warm"], z["rain"], z["evap"]])
    return p, Past(now, z["at"][s, 1] * 1000 + 500, (1229 - z["at"][s, 0]) * 1000 + 500, change).at


def one(args):
    return whole(args)[:4]


def whole(args):
    """Squares, bog and fen peat by age and arm, the water unaccounted for, and the silt laid on floodplains."""
    path, s, steps, arms, rules = args
    z = np.load(path)
    first = lambda at: lambda age: {k: v[:arms] if k == "pet" else v for k, v in at(age).items()}  # noqa: E731
    p, at = take(z, s)
    rules, wet = dict(rules), {"told": True}
    rain_fed = {"warmest": rules.pop("warmest")} if "warmest" in rules else {}  # of the bogs alone
    if rules.pop("sea"):  # of the fens alone
        b = Behind(*(z[f"s_{k}"].astype(float) for k in ("z", "sill", "far", "levels"))).some(s[z["floodplain"][s] > 0.01])
        wet = {"told": False, "river": b, "silt": b.silt(), "height": z["s_height"][s[z["floodplain"][s] > 0.01]]}
    bog, lost = bogs(p, first(at), arms, **month(steps), **rules, **rain_fed)
    f, laid, plain = np.zeros(bog.shape, "f4"), np.zeros(bog.shape, "f4"), np.flatnonzero(z["floodplain"][s] > 0.01)
    if len(plain):
        q, at = take(z, s[plain])
        f[:, :, plain], laid[:, :, plain] = fens(q, first(at), arms, silted=True, **month(steps), **rules, **wet)
    return s, bog.astype("f4"), f, lost, laid


def run(path: str, out: str, processes: str, steps: str, arms: str = "1", rules: str = "standard") -> None:
    """`arms`: 1; two on one ground are refused. `rules`: one of peat.RULES, or JSON of what differs from the plain ones."""
    use = RULES[rules] if rules in RULES else RULES["plain"] | json.loads(rules)
    n, t = len(np.load(path)["at"]), time.time()
    if "evaporation" in np.load(path) and int(arms) > 1:
        raise ValueError(f"{path} holds one evaporation, not two")
    if int(arms) > 1:
        raise ValueError(f"in {path} which ground drains too slowly for its rain is reckoned by warmth, which is wrong for the sun: grow each from a file of its own (prepare STORE LINES IN.npz sun)")
    order = np.random.default_rng(0).permutation(n)
    peat = {k: np.zeros((START // 100, int(arms), n), "f4") for k in ("bog", "fen", "silt")}
    with ProcessPoolExecutor(int(processes)) as pool:
        for i, (s, b, f, lost, laid) in enumerate(pool.map(whole, [(path, np.sort(order[j:j + BLOCK]), int(steps), int(arms), use) for j in range(0, n, BLOCK)])):
            assert lost < 1e-6
            peat["bog"][..., s], peat["fen"][..., s], peat["silt"][..., s] = b, f, laid
            if i % 40 == 0:
                print(f"{i * BLOCK:,} of {n:,} squares, {time.time() - t:.0f} s", flush=True)
    z = np.load(path)
    if lowered(z):
        peat[ON_SILT] = peat.pop("fen")
    np.savez_compressed(out, at=z["at"], floodplain=z["floodplain"], arms=[str(z["evaporation"])] if "evaporation" in z else ARMS[: int(arms)], rules=json.dumps(use), age=np.arange(START - 100, -1, -100), **{k: np.round(v * 100).astype("u2") for k, v in peat.items()})
    print(f"done in {time.time() - t:.0f} s")


def month(steps):
    """The engine's options for a month in `steps` steps."""
    return NAMED["standard"].but(peat_steps=steps).peat()


COMMANDS = {"prepare": prepare, "sea": sea, "climate": climate, "run": run}


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in COMMANDS:
        sys.exit(__doc__.split("\n\n")[1])
    COMMANDS[argv[0]](*argv[1:])
