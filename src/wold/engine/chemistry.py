"""Soil acidity, by the year: a carbonate store dissolved by drainage, then exchangeable bases, with pH from both.

Levels: `off` fixes pH from the tile's base status; `simple` is VSD's soil (Posch and Reinds 2003, RIVM report
259101012) in two layers, with carbonate, organic acids and litter. Amounts are equivalents per m2, concentrations
equivalents per m3 and drainage m a year. Water carries bases as bicarbonate, organic anions, sea salt and whatever strong acid the air adds, whose anions take bases with them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba as nb
import numpy as np

from .core import Places
from .params import (
    CHEM,
    COVER_TEXTURE,
    EXCHANGE,
    ORGANIC,
    SOIL_GROUP,
    TEXTURE_CLASS,
    VALUE,
    WEATHERING,
)

LAYERS = ("top", "sub")
STORES = ("bases", "carbonate", "plants")
FLUXES = ("weathered", "arrived", "taken", "leached", "dissolved")  # by layer; `arrived`: litter and air, or the layer above
_C = {k: v[0] for k, v in CHEM.items()}
_K1KH, _UPTAKE_HALF = _C["k1kh"], _C["uptake_half"]
_DEPOSITION = _C["deposition"]
LOW, HIGH = 2.0, 9.5
STAGNANT = 0.01  # m a year; with less drainage nothing leaves a layer, and the chemistry is out of its depth


@nb.njit(cache=True)
def organic(ph, doc_a, doc_b, groups, pk0, pk1, pk2):
    """Charge of dissolved organic matter, eq/m3. Its strength may shift with pH: pK = pk0 + pk1 pH + pk2 pH2.
    Dissolved carbon is doc_a - doc_b pH, mg/l."""
    doc = max(doc_a - doc_b * ph, 0.0) / 12
    return groups * doc / (1 + 10.0 ** (pk0 + pk1 * ph + pk2 * ph * ph - ph))


@nb.njit(cache=True)
def alkalinity(ph, co2, doc_a, doc_b, kal, al_n, groups, pk0, pk1, pk2):
    """Bases that water at this pH carries beyond sea salt, eq/m3: bicarbonate and organic anions less H and Al."""
    h = 10.0 ** (3 - ph)
    return _K1KH * co2 / h + organic(ph, doc_a, doc_b, groups, pk0, pk1, pk2) - h - 3 * 10.0 ** (3 + kal - al_n * ph)


def carriers(ph, co2, doc_a, doc_b, kal, al_n, *acid):
    """The parts of `alkalinity`, eq/m3: bicarbonate, organic anions, H and Al."""
    h = 10.0 ** (3 - ph)
    return _K1KH * co2 / h, organic(ph, doc_a, doc_b, *acid), h, 3 * 10.0 ** (3 + kal - al_n * ph)


@nb.njit(cache=True)
def saturation(ph, bases, kh, k_al, kal, al_n):
    """Share of exchange sites held by bases (Gapon), for water with `bases` eq/m3, taken as divalent."""
    root = math.sqrt(max(bases, 1e-9) / 2000)
    return 1 / (1 + (10.0 ** (kh - ph) + 10.0 ** (k_al + (kal - al_n * ph) / 3)) / root)


@nb.njit(cache=True)
def _held(ph, salt, q, cec, want, s):
    co2, doc_a, doc_b, kal, al_n, groups, pk0, pk1, pk2, kh, k_al = s
    c = max(alkalinity(ph, co2, doc_a, doc_b, kal, al_n, groups, pk0, pk1, pk2) + salt, 1e-6)
    held = cec * saturation(ph, c, kh, k_al, kal, al_n)
    taken = want * c / (c + _UPTAKE_HALF)
    return held, q * c, taken


@nb.njit(cache=True)
def _solve(have, salt, q, cec, want, s, top):
    """The pH at which held, leached and taken bases add up to what there is."""
    lo, hi = LOW, top
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        held, out, taken = _held(mid, salt, q, cec, want, s)
        if held + out + taken < have:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@nb.njit(cache=True)
def calcite_ph(co2, celsius):
    """pH of water in balance with calcite and CO2: constants of Plummer and Busenberg 1982."""
    t = celsius + 273.15
    lg = math.log10(t)
    kc = -171.9065 - 0.077993 * t + 2839.319 / t + 71.595 * lg
    kh = 108.3865 + 0.01985076 * t - 6919.53 / t - 40.45154 * lg + 669365 / t**2
    k1 = -356.3094 - 0.06091964 * t + 21834.37 / t + 126.8339 * lg - 1684915 / t**2
    k2 = -107.8871 - 0.03252849 * t + 5151.79 / t + 38.92561 * lg - 563713.9 / t**2
    # [Ca] = [HCO3] / 2 and [Ca][HCO3] K2 / [H] = Kc
    return -(2 * (kh + k1 + math.log10(co2)) - math.log10(2) + k2 - kc) / 3


@nb.njit(cache=True, parallel=True)
def _step(bases, carb, plants, ph, base_sat, area, cec, props, weather, roots, limit, salt_in, acid, want, drain, dt, flux, unsolved):
    R, L, H, _ = bases.shape
    for r in nb.prange(R):
        for j in range(L):
            for h in range(H):
                if area[j, h] <= 0:
                    continue
                litter = plants[r, j, h] * (1 - math.exp(-dt))
                plants[r, j, h] -= litter
                salt_flux = salt_in[r, j] * dt
                come = litter + _DEPOSITION * dt  # bases arriving from above; those of sea salt pass through
                for k in range(2):
                    x = props[j, h, k]
                    s = (x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10])
                    flows = drain[r, j, h, k] >= STAGNANT
                    q = drain[r, j, h, k] * dt if flows else 0.0
                    salt = (salt_flux + acid[r] * dt) / q if flows else 0.0
                    wish = want[r, j, h] * roots[k] * dt
                    fresh = weather[j, h, k] * dt
                    passing = salt_flux if flows else 0.0
                    have = bases[r, j, h, k] + come + passing + fresh
                    at = limit[j, h, k]  # soil never passes calcite's pH: bases beyond it form calcite
                    held, out, taken = _held(at, salt, q, cec[j, h, k], wish, s)
                    dissolved = held + out + taken - have
                    if dissolved > carb[r, j, h, k]:
                        dissolved = carb[r, j, h, k]
                        at = _solve(have + dissolved, salt, q, cec[j, h, k], wish, s, at)
                    have += dissolved
                    carb[r, j, h, k] -= dissolved
                    held, out, taken = _held(at, salt, q, cec[j, h, k], wish, s)
                    unsolved[r, j, h, k] = max(unsolved[r, j, h, k], abs(have - out - taken - held))
                    held = have - out - taken  # what the solver leaves over stays on the soil, and is reported
                    bases[r, j, h, k] = held
                    plants[r, j, h] += taken
                    ph[r, j, h, k] = at
                    base_sat[r, j, h, k] = held / cec[j, h, k]
                    f = flux[r, j, h, k]
                    f[0] += fresh
                    f[1] += come
                    f[2] += taken
                    come = out - passing
                    f[3] += come
                    f[4] += dissolved


def _soil(places: Places, rocks: list[str], covers: list[str], organic_acids: str):
    """Per place, habitat and layer: exchange capacity (eq/m2), constants, weathering per m, layer depth, bulk density."""
    shape = (*places.area.shape, 2)
    cec, props, weather, mass = np.zeros(shape), np.zeros((*shape, 11)), np.zeros(shape), np.zeros(shape)
    thick = np.stack([np.minimum(_C["top_m"], places.soil_depth), np.maximum(places.soil_depth - _C["top_m"], 0.05)], -1)
    for (j, h, k) in np.ndindex(shape):
        tex = places.texture[j, h]
        peat = covers[j] == "peat" and tex == COVER_TEXTURE["peat"]
        group = "peat" if peat else SOIL_GROUP[tex]
        cls, clay = TEXTURE_CLASS[tex]
        carbon = _C["carbon_peat"] if peat else _C["carbon_top"] if k == 0 else _C["carbon_sub"]
        rho = 1 / (0.625 + 0.05 * carbon + 0.0015 * clay) if carbon <= 5 else 1.55 - 0.0814 * carbon if carbon < 15 else 0.725 - 0.337 * math.log10(carbon)
        meq = (0.44 * 6.5 + 3.0) * clay + (5.1 * 6.5 - 5.9) * carbon  # meq/kg at pH 6.5
        mass[j, h, k] = rho * 1000 * thick[j, h, k]
        cec[j, h, k] = max(meq, 5.0) * mass[j, h, k] / 1000
        kh, k_al, kal, al_n = EXCHANGE[group][k]
        props[j, h, k] = (_C["co2_air"] * _C["co2_top" if k == 0 else "co2_sub"], 54.02 + {1: 0.0, 2: -12.7, 3: -8.1}.get(cls, -11.8), 6.67, kal, al_n, *ORGANIC[organic_acids], kh, k_al)
        source = "organic" if peat else WEATHERING["parent"].get(covers[j]) or WEATHERING["parent"].get(rocks[j], "intermediate")
        wrc = 1 if source == "organic" else WEATHERING["class"][source][cls - 1]
        weather[j, h, k] = 500 * (wrc - 0.5) * (0.70 if cls == 1 else 0.85) / 1e4 * thick[j, h, k]
    return cec, props, weather, mass


@dataclass
class Chemistry:
    """(runs, places, habitats, layers). `litter` is the bases a full year's litterfall returns, eq/m2, by run (or
    by run, place and habitat); plants take up the same amount where the soil can give it. `carbonate` is the
    starting share by mass, by place and layer. `acid` is strong acid from the air, eq/m2 a year, by run."""

    places: Places
    rocks: list[str]
    covers: list[str]
    tas: np.ndarray  # mean of the year, by place
    litter: np.ndarray
    carbonate: np.ndarray
    start: float = 1.0  # share of exchange sites holding bases
    acid: np.ndarray | None = None
    level: str = "simple"
    organic_acids: str = "oliver"  # or "santore": a tenth of the charge at pH 4, too little for measured soil water
    base_status: np.ndarray | None = None

    def __post_init__(self):
        if self.level not in ("off", "simple"):
            raise ValueError(f"unknown level {self.level!r}")
        p, runs = self.places, len(self.litter)
        self.cec, self.props, weather, mass = _soil(p, self.rocks, self.covers, self.organic_acids)
        a = _C["weather_kelvin"]
        self.weather = weather * np.exp(a / 281 - a / (273 + np.asarray(self.tas)))[:, None, None]
        self.set_limit()
        shape = (runs, *self.cec.shape)
        self.want = np.broadcast_to(np.asarray(self.litter, float).reshape(runs, *np.shape(self.litter)[1:] or (1, 1)), shape[:3]).copy()
        self.acid = np.zeros(runs) if self.acid is None else np.asarray(self.acid, float)
        top = 1 - VALUE["root_beta"] ** (100 * _C["top_m"])
        self.roots = np.array([top, 1 - top])
        filled = np.full(self.cec.shape, self.start)
        self.state = {"bases": np.broadcast_to(self.cec * filled, shape).copy(),
                      "carbonate": np.broadcast_to(np.asarray(self.carbonate, float)[:, None, :] * mass * 1000 / 50.04, shape).copy(),
                      "plants": self.want.copy()}
        self.ph, self.base_saturation = np.full(shape, np.nan), np.broadcast_to(filled, shape).copy()
        if self.level == "off":
            b = np.full(p.area.shape, 0.5) if self.base_status is None else self.base_status
            self.ph[:] = (_C["ph_at_0"] + (_C["ph_at_1"] - _C["ph_at_0"]) * b)[..., None]
        self.books = np.zeros((*shape[:3], 3))  # weathered and deposited, leached, edited
        self.leaving, self.unsolved = np.zeros(shape), np.zeros(shape)
        self.stagnant = np.zeros(shape, bool)  # layers with too little drainage for their pH to mean anything
        self.last = np.zeros((*shape, len(FLUXES)))  # the past year's flows, eq/m2
        self.log: list[tuple] = []
        self.opening = self.stored()

    def set_limit(self) -> None:
        """The pH of calcite, after soil CO2 changes."""
        self.limit = np.vectorize(calcite_ph)(self.props[..., 0], np.asarray(self.tas, float)[:, None, None])

    def edit(self, store: str, change, why: str) -> np.ndarray:
        """Add bases (eq/m2; negative takes them) to a store. None goes below empty. Returns, books and logs what moved."""
        if store not in STORES:
            raise ValueError(f"unknown store {store!r}; choose from {STORES}")
        s = self.state[store]
        new = np.maximum(s + change, 0.0) * 1.0
        if store == "bases":
            new = np.minimum(new, np.maximum(self.cec, s))
        moved = new - s
        self.state[store] = np.ascontiguousarray(new)
        self.books[..., 2] += moved if store == "plants" else moved.sum(-1)
        self.log.append((store, why, moved))
        return moved

    def year(self, rain: np.ndarray, drain: np.ndarray, steps: int = 1) -> dict[str, np.ndarray]:
        """One year from rain (runs, places; m) and water leaving each layer (runs, places, habitats, layers; m).
        Returns pH and base saturation, by layer."""
        if self.level == "simple":
            s, flux = self.state, np.zeros(self.last.shape)
            args = [np.ascontiguousarray(np.asarray(v, float)) for v in (rain * _C["sea_salt"], self.acid, self.want, drain)]
            for _ in range(steps):
                _step(s["bases"], s["carbonate"], s["plants"], self.ph, self.base_saturation, self.places.area, self.cec, self.props,
                      self.weather, self.roots, self.limit, *args, 1.0 / steps, flux, self.unsolved)
            self.books[..., 0] += flux[..., 0].sum(-1) + _DEPOSITION * (self.places.area > 0)
            self.books[..., 1] += flux[..., 1, 3]
            self.last = flux
            self.stagnant = (np.asarray(drain) < STAGNANT) & (self.places.area > 0)[..., None]
            salt = (rain * _C["sea_salt"])[..., None, None]
            self.leaving = np.where(drain >= STAGNANT, (flux[..., 3] + salt) / np.maximum(drain, STAGNANT), 0.0)  # bases in the water, eq/m3
        return {"ph": self.ph, "base_saturation": self.base_saturation}

    def measured(self, way: str = "water") -> np.ndarray:
        """pH as a laboratory finds it, 2.5 l to 1 kg of dry soil, open to the air: in `water`, or in `cacl2` at
        10 mol/m3. A sensitivity, not a prediction: the exchanger is taken to hold its base saturation while its
        water is diluted or salted, so the bases are not conserved."""
        thin = _C["field_water"] / 2.5
        out = np.full(self.ph.shape, np.nan)
        for i in np.ndindex(out.shape):
            if not np.isfinite(self.ph[i]):
                continue
            _, doc_a, doc_b, kal, al_n, groups, *pk, kh, k_al = self.props[i[1:]]
            old = alkalinity(self.ph[i], *self.props[i[1:]][:9])
            anions = max(self.leaving[i] - old, 0.0) * thin + (20.0 if way == "cacl2" else 0.0)
            doc = max(doc_a - doc_b * self.ph[i], 0.0)
            lo, hi = LOW, HIGH
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                c = alkalinity(mid, _C["co2_air"], doc, 0.0, kal, al_n, groups * thin, *pk) + anions
                lo, hi = (mid, hi) if saturation(mid, max(c, 1e-6), kh, k_al, kal, al_n) < self.base_saturation[i] else (lo, mid)
            out[i] = 0.5 * (lo + hi)
        return out

    def stored(self) -> np.ndarray:
        s = self.state
        return s["bases"].sum(-1) + s["carbonate"].sum(-1) + s["plants"]

    def residual(self) -> np.ndarray:
        """Bases unaccounted for since the start, eq/m2 (runs, places, habitats); sea salt passes through and is left out."""
        came, leached, edited = np.moveaxis(self.books, -1, 0)
        return (came + edited - leached - (self.stored() - self.opening)) * (self.places.area > 0)
