"""State, fluxes and the stepper. Arrays are (run, place, habitat); every run may use other levels.

Levels of each process, `off` being a stated stand-in:
  soil    off: a fixed index per habitat; simple: one store stepped by the month, as ForClim does; fine: the
          same store in short steps; detailed: two layers, in short steps
  table   off: fixed wetness per habitat; simple: one level per place that feeds roots within reach; river: the
          same, but water under the riverbank stands at the river's fixed level, drawn from and drained to the river
  canopy  off: the fixed canopy named by `cover`; on: crown cover as last given to `accept`, with bare ground
          between crowns; grass: the same with grass between them
Weather comes in from outside (`weather.py`).

Between steps `edit` changes a store and books the water moved; `supply` and `scale` replace or
multiply what goes into a process.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numba as nb
import numpy as np

from . import water as eq
from .params import CANOPY, DAYS, FIXED_INDEX, TEXTURES, VALUE

SOIL = ("off", "simple", "fine", "detailed")
TABLE = ("off", "simple", "river")
BANK = "riverbank"
FEEDBACK = {"off": None, "on": "bare", "grass": "grass"}  # what lies between crowns
STEPS = {"off": 1, "simple": 1, "fine": 20, "detailed": 20}  # steps a month
STORES = ("soil", "subsoil", "snow", "table")
INPUTS = ("tas", "pr", "pet", "cover", "wetness", "index")
FLUXES = ("rain", "intercepted", "evaporated", "stream", "edited")  # mm over the place's land


@dataclass
class Places:
    """What does not change: (places, habitats) unless noted. `area` sums to 1 over the land habitats."""

    names: list[str]
    habitats: list[str]
    area: np.ndarray
    soil_depth: np.ndarray
    height: np.ndarray  # over the stream, m
    wetness: np.ndarray  # the fixed value
    texture: np.ndarray  # names


@nb.njit(cache=True, parallel=True, nogil=True)
def _month(soil, sub, snow, table, area, by_river, height, cap, cap_top, depth, hyd, sy, top_table, soil_level, table_level, index,
           steps, pr, pet, tas, catch, demand, top_roots, beta, recession, days, wet, evap, want, risen, recharge, caught, passed, drawn_top, flux):
    R, L, H = soil.shape
    for r in nb.prange(R):
        n, how = steps[r], soil_level[r]
        dt = 1.0 / n
        for j in range(L):
            for h in range(H):
                wet[r, j, h] = 0.0
                evap[r, j, h] = want[r, j, h] = risen[r, j, h] = recharge[r, j, h] = 0.0
                caught[r, j, h] = 0.0
                passed[r, j, h] = drawn_top[r, j, h] = 0.0 if how == 3 else np.nan  # only two layers can tell
            for _ in range(n):
                gain, straight = 0.0, 0.0
                for h in range(H):
                    a = area[j, h]
                    if a <= 0:
                        continue
                    p, e0 = pr[r, j] * dt, pet[r, j] * dt
                    reach, below = 0.0, 0.0
                    river = table_level[r] == 2 and by_river[h]
                    if table_level[r] > 0:
                        level = 0.0 if river else table[r, j] / (1000 * sy[j])
                        below = max(height[j, h] - level, 0.0)
                        k, hb, lam = hyd[j, h]
                        reach = eq.rise_max(below - depth[j, h], k, hb, lam) * days * dt
                        wet[r, j, h] += beta ** (100 * below) * dt
                    c, q = catch[r, j, h], demand[r, j, h]
                    if how == 0:
                        pi = c * p
                        d = q * max(e0 - pi, 0.0)
                        e = min(index[r, j, h] * d, p - pi)
                        rise, drain = 0.0, p - pi - e
                    elif how < 3:
                        soil[r, j, h], _z, snow[r, j, h], pi, e, d, rise, drain = eq.simple(
                            soil[r, j, h], snow[r, j, h], p, e0, tas[r, j], c, q, cap[j, h], reach, dt)
                    else:
                        soil[r, j, h], sub[r, j, h], snow[r, j, h], pi, e, d, rise, drain, spill, top = eq.detailed(
                            soil[r, j, h], sub[r, j, h], snow[r, j, h], p, e0, tas[r, j], c, q, cap[j, h], cap_top[j, h],
                            top_roots[j, h], reach, dt)
                        passed[r, j, h] += spill
                        drawn_top[r, j, h] += top
                    caught[r, j, h] += pi
                    evap[r, j, h] += e
                    want[r, j, h] += d
                    risen[r, j, h] += rise
                    recharge[r, j, h] += drain
                    if river:
                        straight += a * (drain - rise)
                    else:
                        gain += a * (drain - rise)
                    flux[r, j, 0] += a * p
                    flux[r, j, 1] += a * pi
                    flux[r, j, 2] += a * e
                if table_level[r] > 0:
                    table[r, j], out = eq.table(table[r, j], gain, top_table[j], days * dt, recession)
                else:
                    out = gain
                flux[r, j, 3] += out + straight


@dataclass
class Engine:
    places: Places
    soil: np.ndarray | list[str]
    table: np.ndarray | list[str]
    canopy: np.ndarray | list[str]
    cover: str = "forest"
    steps: dict = field(default_factory=lambda: dict(STEPS))
    top_m: float = VALUE["top_m"]  # the top of two layers

    def __post_init__(self):
        p = self.places
        self.runs = len(self.soil)
        self._soil, self._table = (np.array([names.index(x) for x in v]) for names, v in ((SOIL, self.soil), (TABLE, self.table)))
        self._fed = np.array([x != "off" for x in self.canopy])
        self._open = np.array([CANOPY[FEEDBACK[x] or "bare"][1] for x in self.canopy])[:, None, None]
        self._steps = np.array([self.steps[x] for x in self.soil])
        shape = (self.runs, *p.area.shape)
        self.cap = VALUE["awc_mm_m"] * p.soil_depth
        self.cap_top = VALUE["awc_mm_m"] * np.minimum(p.soil_depth, self.top_m)
        beta = VALUE["root_beta"]
        self.top_roots = (1 - beta ** (100 * np.minimum(p.soil_depth, self.top_m))) / (1 - beta ** (100 * np.maximum(p.soil_depth, 1e-6)))
        hyd = np.array([[TEXTURES[t] for t in row] for row in p.texture])
        self._hyd = hyd[..., [2, 0, 1]]
        self._yield = (hyd[..., 3] * p.area).sum(-1)
        self._top = 1000 * self._yield * (p.area * p.height).sum(-1)  # the whole place saturated
        two = self._two = self._soil == SOIL.index("detailed")
        self.state = {
            "soil": np.where(two[:, None, None], self.cap_top, np.where(self._soil[:, None, None] > 0, self.cap, 0.0)),
            "subsoil": np.where(two[:, None, None], self.cap - self.cap_top, 0.0),
            "snow": np.zeros(shape), "table": np.zeros(shape[:2]),
        }
        self.state = {k: np.ascontiguousarray(v, float).copy() for k, v in self.state.items()}
        self.seen = np.zeros(shape)  # no crowns until `accept` says otherwise
        self.supply: dict[str, np.ndarray] = {}
        self.scale: dict[str, np.ndarray] = {}
        self.log: list[tuple] = []
        self.books = np.zeros((*shape[:2], len(FLUXES)))
        self.start = self.stored()
        self.last = {}

    # ---- from outside ----------------------------------------------------------------------------

    def accept(self, cover: np.ndarray) -> None:
        """Crown cover (0-1) of each run, place and habitat, for runs whose canopy feeds back."""
        self.seen = np.clip(np.broadcast_to(cover, self.seen.shape), 0.0, 1.0).astype(float)

    def edit(self, store: str, change, why: str) -> np.ndarray:
        """Add water (mm; negative takes it) to a store: `soil`, `subsoil` and `snow` by habitat, `table` by
        place. No store goes below empty, nor a soil above full. Returns, books and logs what moved."""
        if store not in STORES:
            raise ValueError(f"unknown store {store!r}; choose from {STORES}")
        s = self.state[store]
        new = s + change
        if store != "table":
            on = {"soil": self._soil > 0, "subsoil": self._two, "snow": self._soil > 0}[store][:, None, None]
            full = {"soil": np.where(self._two[:, None, None], self.cap_top, self.cap),
                    "subsoil": self.cap - self.cap_top, "snow": np.inf}[store]
            new = np.where(on & (self.places.area > 0), np.clip(new, 0.0, np.maximum(full, s)), s)
        else:
            new = np.where((self._table > 0)[:, None], np.minimum(new, np.maximum(self._top, s)), s)
        moved = new - s
        self.state[store] = np.ascontiguousarray(new)
        self.books[..., FLUXES.index("edited")] += moved if store == "table" else (moved * self.places.area).sum(-1)
        self.log.append((store, why, moved))
        return moved

    def _in(self, name: str, value):
        if name in self.supply:
            value = np.broadcast_to(self.supply[name], np.shape(value))
        return value * self.scale[name] if name in self.scale else value

    # ---- steps -----------------------------------------------------------------------------------

    def _canopy(self):
        """Share of rain caught, and demand over a closed forest's. Cover from outside counts as crown cover."""
        cover, demand = CANOPY[self.cover]
        fed = self._fed[:, None, None]
        c = np.clip(self._in("cover", np.where(fed, self.seen, cover)), 0.0, 1.0)
        d = np.where(fed | ("cover" in self.supply) | ("cover" in self.scale), self._open + (1.0 - self._open) * c, demand)
        return VALUE["interception"] * c, d

    def month(self, tas, pr, pet) -> dict[str, np.ndarray]:
        """One month from (runs, places) climate. Returns what each habitat drew, wanted, took from the water
        table and drained (mm), what its leaves caught, what passed and was drawn from the top layer (nan unless the
        soil has two), and the share of its roots under water."""
        shape = self.seen.shape
        s, p = self.state, self.places
        f = {k: np.zeros(shape) for k in ("wet", "evap", "want", "risen", "recharge", "caught", "passed", "drawn_top")}
        flux = np.zeros((*shape[:2], 4))
        tas, pr, pet = (np.ascontiguousarray(self._in(k, np.asarray(v, float))) for k, v in (("tas", tas), ("pr", pr), ("pet", pet)))
        catch, demand = (np.ascontiguousarray(np.broadcast_to(v, shape)) for v in self._canopy())
        index = self._in("index", np.broadcast_to([FIXED_INDEX[h] for h in p.habitats], shape))
        _month(s["soil"], s["subsoil"], s["snow"], s["table"], p.area, np.array([h == BANK for h in p.habitats]), p.height, self.cap, self.cap_top, p.soil_depth, self._hyd,
               self._yield, self._top, self._soil, self._table, np.ascontiguousarray(index), self._steps, pr, pet, tas, catch,
               demand, self.top_roots, VALUE["root_beta"], VALUE["recession_days"], DAYS, *f.values(), flux)
        self.books[..., :4] += flux
        f["wet"] = np.where((self._table > 0)[:, None, None], f["wet"], p.wetness)
        return f

    def year(self, climate: dict[str, np.ndarray], keep: bool = False) -> dict[str, np.ndarray]:
        """Twelve months from (runs, places, 12) climate. Returns, by habitat, `index` (water drawn over
        water wanted) and `wetness`, both over months of 5.5 degC or more."""
        shape = self.seen.shape
        e, d, w, n = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros((*shape[:2], 1))
        months = []
        for m in range(12):
            t = self._in("tas", climate["tas"][..., m])
            f = self.month(climate["tas"][..., m], climate["pr"][..., m], climate["pet"][..., m])
            on = (t >= VALUE["grow_t"])[..., None]
            e, d, w, n = e + f["evap"] * on, d + f["want"] * on, w + f["wet"] * on, n + on
            if keep:
                months.append(f | {k: v.copy() for k, v in self.state.items()})
        fixed = np.broadcast_to([FIXED_INDEX[h] for h in self.places.habitats], shape)
        index = np.where(d > 0, np.minimum(e / np.maximum(d, 1e-9), 1.0), 1.0)
        index = np.where((self._soil == 0)[:, None, None], self._in("index", fixed), index)
        wet = np.where((self._table > 0)[:, None, None], w / np.maximum(n, 1), self.places.wetness)
        out = {"index": index, "wetness": np.clip(self._in("wetness", wet), 0.0, 1.0)}
        if keep:
            out["months"] = {k: np.stack([f[k] for f in months], -1) for k in months[0]}
        return out

    # ---- books -----------------------------------------------------------------------------------

    def stored(self) -> np.ndarray:
        """Water held (mm over the place's land), (runs, places)."""
        s = self.state
        return ((s["soil"] + s["subsoil"] + s["snow"]) * self.places.area).sum(-1) + s["table"]

    def residual(self) -> np.ndarray:
        """Water unaccounted for since the start, mm: zero but for rounding."""
        rain, caught, evap, stream, edited = np.moveaxis(self.books, -1, 0)
        return rain + edited - caught - evap - stream - (self.stored() - self.start)
