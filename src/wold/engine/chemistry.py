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
from .params import CHEM, COVER_TEXTURE, EXCHANGE, SOIL_GROUP, TEXTURE_CLASS, VALUE, WEATHERING

LAYERS = ("top", "sub")
STORES = ("bases", "carbonate", "plants")
FLUXES = ("weathered", "deposited", "leached", "edited")
_C = {k: v[0] for k, v in CHEM.items()}
_K1KH, _M, _K_ORG, _UPTAKE_HALF = _C["k1kh"], _C["acid_groups"], 10 ** (3 - _C["pk_organic"]), _C["uptake_half"]
_DEPOSITION = _C["deposition"]
LOW, HIGH = 2.0, 9.5


@nb.njit(cache=True)
def alkalinity(ph, co2, doc_a, kal, al_n):
    """Bases that water at this pH carries beyond sea salt, eq/m3: bicarbonate and organic anions less H and Al."""
    h = 10.0 ** (3 - ph)
    doc = max(54.02 + doc_a - 6.67 * ph, 0.0) / 12
    return _K1KH * co2 / h + _M * doc * _K_ORG / (_K_ORG + h) - h - 3 * 10.0 ** (3 + kal - al_n * ph)


@nb.njit(cache=True)
def saturation(ph, bases, kh, k_al, kal, al_n):
    """Share of exchange sites held by bases (Gapon), for water with `bases` eq/m3, taken as divalent."""
    root = math.sqrt(max(bases, 1e-9) / 2000)
    return 1 / (1 + (10.0 ** (kh - ph) + 10.0 ** (k_al + (kal - al_n * ph) / 3)) / root)


@nb.njit(cache=True)
def _held(ph, salt, q, cec, want, s):
    co2, doc_a, kal, al_n, kh, k_al = s
    c = max(alkalinity(ph, co2, doc_a, kal, al_n) + salt, 1e-6)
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
def _step(bases, carb, plants, ph, base_sat, area, cec, props, weather, roots, limit, salt_in, acid, want, drain, dt, flux):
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
                    s = (props[j, h, k, 0], props[j, h, k, 1], props[j, h, k, 2], props[j, h, k, 3], props[j, h, k, 4], props[j, h, k, 5])
                    q = max(drain[r, j, h, k] * dt, 1e-6)
                    salt = (salt_flux + acid[r] * dt) / q
                    wish = want[r, j, h] * roots[k] * dt
                    fresh = weather[j, h, k] * dt
                    have = bases[r, j, h, k] + come + salt_flux + fresh
                    dissolved, at = 0.0, 0.0
                    if carb[r, j, h, k] > 0:
                        at = limit[j, h, k]
                        held, out, taken = _held(at, salt, q, cec[j, h, k], wish, s)
                        dissolved = min(held + out + taken - have, carb[r, j, h, k])  # below zero, calcite forms
                        have += dissolved
                    if carb[r, j, h, k] <= 0 or dissolved >= carb[r, j, h, k]:
                        at = _solve(have, salt, q, cec[j, h, k], wish, s, HIGH)
                    carb[r, j, h, k] -= dissolved
                    held, out, taken = _held(at, salt, q, cec[j, h, k], wish, s)
                    held = have - out - taken  # what rounding leaves stays on the soil
                    bases[r, j, h, k] = held
                    plants[r, j, h] += taken
                    ph[r, j, h, k] = at
                    base_sat[r, j, h, k] = min(held / cec[j, h, k], 1.0)
                    come = out - salt_flux
                    flux[r, j, h, 0] += fresh
                flux[r, j, h, 1] += _DEPOSITION * dt
                flux[r, j, h, 2] += come


def _soil(places: Places, rocks: list[str], covers: list[str]):
    """Per place, habitat and layer: exchange capacity (eq/m2), constants, weathering per m, layer depth, bulk density."""
    shape = (*places.area.shape, 2)
    cec, props, weather, mass = np.zeros(shape), np.zeros((*shape, 6)), np.zeros(shape), np.zeros(shape)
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
        props[j, h, k] = (_C["co2_air"] * _C["co2_top" if k == 0 else "co2_sub"], {1: 0.0, 2: -12.7, 3: -8.1}.get(cls, -11.8), kal, al_n, kh, k_al)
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
    base_status: np.ndarray | None = None

    def __post_init__(self):
        if self.level not in ("off", "simple"):
            raise ValueError(f"unknown level {self.level!r}")
        p, runs = self.places, len(self.litter)
        self.cec, self.props, weather, mass = _soil(p, self.rocks, self.covers)
        a = _C["weather_kelvin"]
        self.weather = weather * np.exp(a / 281 - a / (273 + np.asarray(self.tas)))[:, None, None]
        self.limit = np.array([[[calcite_ph(self.props[j, h, k, 0], self.tas[j]) for k in range(2)] for h in range(p.area.shape[1])]
                               for j in range(len(p.names))])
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
        self.books = np.zeros((*shape[:3], len(FLUXES)))
        self.log: list[tuple] = []
        self.opening = self.stored()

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
        self.books[..., 3] += moved if store == "plants" else moved.sum(-1)
        self.log.append((store, why, moved))
        return moved

    def year(self, rain: np.ndarray, drain: np.ndarray, steps: int = 1) -> dict[str, np.ndarray]:
        """One year from rain (runs, places; m) and water leaving each layer (runs, places, habitats, layers; m).
        Returns pH and base saturation, by layer."""
        if self.level == "simple":
            s, flux = self.state, np.zeros((*self.want.shape, 3))
            args = [np.ascontiguousarray(np.asarray(v, float)) for v in (rain * _C["sea_salt"], self.acid, self.want, drain)]
            for _ in range(steps):
                _step(s["bases"], s["carbonate"], s["plants"], self.ph, self.base_saturation, self.places.area, self.cec, self.props,
                      self.weather, self.roots, self.limit, *args, 1.0 / steps, flux)
            self.books[..., :3] += flux
        return {"ph": self.ph, "base_saturation": self.base_saturation}

    def stored(self) -> np.ndarray:
        s = self.state
        return s["bases"].sum(-1) + s["carbonate"].sum(-1) + s["plants"]

    def residual(self) -> np.ndarray:
        """Bases unaccounted for since the start, eq/m2 (runs, places, habitats); sea salt passes through and is left out."""
        weathered, deposited, leached, edited = np.moveaxis(self.books, -1, 0)
        on = self.places.area > 0
        return (weathered + deposited + edited - leached - (self.stored() - self.opening)) * on
