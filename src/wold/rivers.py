"""Rivers as linked lines: flow by month, width, depth and speed on the 50 m routing.

Yearly flow is `habitat.runoff` summed down the river. The engine shares it over the months. Depth and speed follow from
any flow handed in, so a flood, a dry week or another century works the same way. The climate is HadUK-Grid's mean of 1981 to 2010.

    python -m wold.rivers out/rivers                    all of Great Britain, as britain-<name by content>.npz; about 10 GB of memory
    python -m wold.rivers FILE XMIN YMIN XMAX YMAX      a box; rivers that rise outside it come out too small
    ... --waits once                                    by warmth and one average year; without it by the sun and thirty recorded years, as the report's lines (`cut`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import numba as nb
import numpy as np

from . import habitat
from .grid import YEAR_DAYS, YEAR_S, Grid, block_mean
from .sources.climate import USUAL

RES = 50.0
BRITAIN = (0, 0, 660_000, 1_230_000)
PARAMS = {
    "station_width_exp": (0.26, "Leopold and Maddock 1953, USGS PP 252: width at one place grows as flow^0.26"),
    "station_depth_exp": (0.40, "Leopold and Maddock 1953: and depth as flow^0.40"),
    "width_at_mean": (8.04, "measured: water width, m, at a mean flow of 1 m3/s. 984 of the least modified River Habitat Survey sites, England (Environment Agency, OGL v3; experiments/river_size.py). On land left out 62 % are within 1.5"),
    "width_exp": (0.458, "measured: as width_at_mean"),
    "survey_intercept": (2.251752, "measured: log water width in metres at mean and specific flows of one in m3/s and m3/s/km2. River Habitat Survey, 983 English build sites (Environment Agency, OGL v3, experiments/survey_width.yaml)"),
    "survey_flow_exp": (0.450535, "measured: as survey_intercept, slope on log mean flow"),
    "survey_specific_exp": (0.092735, "measured: as survey_intercept, slope on log flow per square kilometre"),
    "line_scale": (0.790088, "measured: median survey to flow width ratio on 95 English build reaches with a mapped line and no section (Environment Agency, OGL v3, experiments/line_width.yaml)"),
    "section_intercept": (1.630606, "measured: log survey width intercept for mapped cross-sections, English River Habitat Survey build sites (Environment Agency, OGL v3, experiments/reach_width.yaml)"),
    "section_flow_exp": (0.322946, "measured: as section_intercept, slope on log mean flow"),
    "section_specific_exp": (0.086836, "measured: as section_intercept, slope on log specific flow"),
    "section_width_exp": (0.294807, "measured: as section_intercept, slope on log median cross-section width"),
    "mapped_intercept": (1.722311, "measured: log survey width intercept where a water polygon matches, experiments/survey_width.yaml"),
    "mapped_flow_exp": (0.336143, "measured: as mapped_intercept, slope on log mean flow"),
    "mapped_specific_exp": (0.083784, "measured: as mapped_intercept, slope on log specific flow"),
    "mapped_width_exp": (0.252319, "measured: as mapped_intercept, slope on log polygon width"),
    "bankfull_at_mean": (9.596, "measured: bankfull width, m, at a mean flow of 1 m3/s. 983 of the least modified River Habitat Survey build sites, England (Environment Agency, OGL v3; experiments/river_width_floods.yaml). On land left out 62 % are within 1.5"),
    "bankfull_exp": (0.366, "measured: as bankfull_at_mean"),
    "flood_days_intercept": (2.092, "measured: log flood days a year over the 1.5-year natural bank, fitted by L1 to 139 English build gauges (Environment Agency Hydrology API, OGL v3; experiments/river_width_floods.yaml)"),
    "flood_days_bare_chalk": (2.815, "measured: as flood_days_intercept; slope on basin bare chalk share"),
    "flood_days_runoff_exp": (-0.263, "measured: as flood_days_intercept; slope on log basin mean runoff, mm a year"),
    "flood_days_floodplain": (2.901, "measured: as flood_days_intercept; slope on basin floodplain share, capped at flood_days_floodplain_cap"),
    "flood_days_floodplain_cap": (0.25, "prior: cap on basin floodplain share in flood_days so flat fenland basins do not extrapolate beyond gauged rivers (experiments/river_width_floods.yaml)"),
    "flood_days_floodplain_default": (0.076, "measured: median basin floodplain share of the 139 English build gauges, used when no floodplain share is supplied (experiments/river_width_floods.yaml)"),
    "flood_days_runoff_floor": (50.0, "prior: minimum mean runoff, mm a year, used in flood_days (experiments/river_width_floods.yaml)"),
    "flood_longest_share": (0.51, "measured: longest unbroken flood as a share of yearly flood days, 139 English build gauges (experiments/floods.yaml)"),
    "flood_wet_year_mult": (2.5, "measured: flood days in the wettest year of ten as a multiple of the mean, 139 English build gauges (experiments/floods.yaml)"),
    "flood_winter_share": (0.89, "measured: share of flood days in October to March, 139 English build gauges (experiments/floods.yaml)"),
    "run_at_mean": (0.273, "measured: same sites, May to September. On land left out 41 % are within 1.5; two surveys of one site agree so on 63 %"),
    "depth_exp": (0.209, "measured: as run_at_mean"),
    "depth_slope_exp": (-0.120, "measured: as run_at_mean"),
    "riffle_share": (0.50, "measured: as run_at_mean; depth on a riffle over that of a run in a river of the same size and slope"),
    "summer_run_log": (-1.62249233, "measured: log run depth in m at unit flow and slope, 240 summer build runs without reported ponding (Environment Agency River Habitat Survey, OGL v3, experiments/summer_depth.yaml)"),
    "summer_run_flow": (0.16075641, "measured: as summer_run_log, exponent on mean flow in m3/s"),
    "summer_run_slope": (-0.16567745, "measured: as summer_run_log, exponent on slope"),
    "summer_riffle_log": (-0.86323078, "measured: as summer_run_log, 365 riffles"),
    "summer_riffle_flow": (0.25586961, "measured: as summer_riffle_log, exponent on mean flow in m3/s"),
    "summer_riffle_slope": (0.08859797, "measured: as summer_riffle_log, exponent on slope"),
    "mapped_riffle_log": (-0.25847395, "measured: experimental summer fit on 223 mapped riffles, experiments/mapped_depth.yaml"),
    "mapped_riffle_flow": (0.34143238, "measured: as mapped_riffle_log, exponent on mean flow in m3/s"),
    "mapped_riffle_slope": (0.10778870, "measured: as mapped_riffle_log, exponent on slope"),
    "mapped_riffle_width": (-0.22193719, "measured: as mapped_riffle_log, exponent on mapped width in m"),
    "slope_widths": (50.0, "prior (landsim priors/rivers.yaml, 20 to 100): slope is taken over this many bankfull widths, several riffles and pools"),
    "slope_min_m": (1000.0, "prior (landsim): and over no less than this, above the noise of OS Terrain 50"),
    "slope_max_m": (10_000.0, "prior (landsim): and no more"),
    "slope_floor": (1e-5, "prior (landsim): flat and tidal reaches"),
    "carve_max_m": (10.0, "prior: deepest cut of a bed below the terrain of its own 50 m pixel. A deeper cut on the recorded network came from a pit on a feeder or a mapped line climbing a hill, not from a channel (experiments/carve_pits.yaml)"),
    "wait_days": (97.0, "measured: with WAITS, fitted to winter over summer flow of 195 near-natural gauges, water waiting once (experiments/autumn_rise.py). "
                  "On basins left out, the middle river is 1.26 times out, 69 % are within 1.5, and each month is 0.22 of the mean flow out"),
}
P = {k: v[0] for k, v in PARAMS.items()}
# Share of the runoff that waits in the ground before it reaches the river, by what it drains through. Fitted with wait_days.
WAITS = {"chalk": 1.0, "limestone": 0.86, "sand and sandstone": 0.90, "other": 0.77}
# The same shares and days, where water leaves the soil by thirty recorded years on evaporation from sun, damp, wind and warmth
# (experiments/river_recorded.yaml).
RECORDED = {"chalk": 1.0, "limestone": 0.51, "sand and sandstone": 0.52, "other": 0.36}
RECORDED_DAYS = 122.0
WAITING = {"recorded": (RECORDED, RECORDED_DAYS), "once": (WAITS, P["wait_days"])}  # shares, days
USUAL_WAIT = "recorded" if USUAL == "sun" else "once"  # `recorded` is the one with evaporation by the sun
COASTS, USUAL_COAST = ("flat", "carried"), "flat"  # what a square past the end of the Met Office's grids has
BEDS = ("stem", "lowest")  # what may set a bed: the largest branch alone, or any pixel above


@nb.njit(cache=True)
def _links(d8, keep, visited):
    """For the kept pixels, numbered along the grid: the number of the pixel downstream, -1 where the river leaves."""
    ny, nx = d8.shape
    number = np.full(ny * nx, -1, np.int32)
    cells = np.flatnonzero(keep.ravel())
    for i in range(cells.size):
        number[cells[i]] = i
    down = np.full(cells.size, -1, np.int32)
    # Share only grows downstream. Once a channel starts, every land pixel
    # below it is a channel too. Walk back uphill to label its feeders.
    for j in range(visited.size - 1, -1, -1):
        i = visited[j]
        r, c = i // nx, i % nx
        dr, dc = _to(d8[r, c])
        if (dr or dc) and 0 <= r + dr < ny and 0 <= c + dc < nx:
            target = number[(r + dr) * nx + c + dc]
            if number[i] >= 0:
                down[number[i]] = target
            else:
                number[i] = target
    return cells, down, number.reshape(d8.shape)


@nb.njit(cache=True, inline="always")
def _to(code):
    if code == 1: return 0, 1  # noqa: E701
    if code == 2: return 1, 1  # noqa: E701
    if code == 4: return 1, 0  # noqa: E701
    if code == 8: return 1, -1  # noqa: E701
    if code == 16: return 0, -1  # noqa: E701
    if code == 32: return -1, -1  # noqa: E701
    if code == 64: return -1, 0  # noqa: E701
    if code == 128: return -1, 1  # noqa: E701
    return 0, 0


@nb.njit(cache=True)
def _gather(d8, land, share, f):
    """Count upstream pixels and sum their channel shares in the same walk.
    Keep the visit order so each pixel can later inherit its downstream label."""
    ny, nx = d8.shape
    waits = np.zeros((ny, nx), np.uint8)
    for r in range(ny):
        for c in range(nx):
            dr, dc = _to(d8[r, c])
            if land[r, c] and (dr or dc) and 0 <= r + dr < ny and 0 <= c + dc < nx:
                waits[r + dr, c + dc] += 1
    count = np.zeros((ny, nx), np.int32)
    visited = np.empty(land.sum(), np.int32)
    total = np.zeros((ny, nx))
    done = 0
    for r0 in range(ny):
        for c0 in range(nx):
            if not land[r0, c0] or waits[r0, c0] != 0:
                continue
            r, c = r0, c0
            while True:
                waits[r, c] = 255  # taken
                visited[done] = r * nx + c
                done += 1
                count[r, c] += 1
                total[r, c] += share[r // f, c // f]
                dr, dc = _to(d8[r, c])
                if not (dr or dc) or not (0 <= r + dr < ny and 0 <= c + dc < nx) or not land[r + dr, c + dc]:
                    break
                n, m = r + dr, c + dc
                count[n, m] += count[r, c]
                total[n, m] += total[r, c]
                waits[n, m] -= 1
                if waits[n, m] != 0:
                    break
                r, c = n, m
    if done != visited.size:
        raise ValueError("the flow directions hold a loop")
    return count, total >= 1 - 1e-9, visited


@nb.njit(cache=True)
def _runoff(number, runoff, f, down, order):
    """Add each pixel's months to its first channel, then pass them downstream."""
    flow = np.zeros((down.size, runoff.shape[2]))
    for r in range(number.shape[0]):
        for c in range(number.shape[1]):
            i = number[r, c]
            if i >= 0:
                for m in range(flow.shape[1]):
                    flow[i, m] += runoff[r // f, c // f, m]
    for i in order:
        d = down[i]
        if d >= 0:
            for m in range(flow.shape[1]):
                flow[d, m] += flow[i, m]
    return flow


@nb.njit(cache=True)
def _order(down):
    """Pixel numbers with each before the one downstream of it."""
    n = down.size
    waits = np.zeros(n, np.int32)
    for i in range(n):
        if down[i] >= 0:
            waits[down[i]] += 1
    out, q = np.empty(n, np.int32), 0
    for i in range(n):
        if waits[i] == 0:
            out[q] = i
            q += 1
    a = 0
    while a < q:
        d = down[out[a]]
        a += 1
        if d >= 0:
            waits[d] -= 1
            if waits[d] == 0:
                out[q] = d
                q += 1
    return out[:q]


@nb.njit(cache=True)
def _carve(down, z, area, by_area, most):
    out = z.copy()
    main = np.full(z.size, -1, np.int64)
    if by_area:
        best = np.full(z.size, -1.0)
        for i in range(z.size):
            d = down[i]
            if d >= 0 and area[i] > best[d]:
                best[d] = area[i]
                main[d] = i
    for i in range(z.size):
        d = down[i]
        if d >= 0 and (not by_area or main[d] == i) and out[d] > out[i]:
            out[d] = max(out[i], z[d] - most)
    lifted = np.zeros(z.size, np.bool_)
    for i in range(z.size - 1, -1, -1):
        d = down[i]
        if d >= 0 and by_area and out[i] < out[d] and (main[d] != i or lifted[d]):
            out[i] = out[d]
            lifted[i] = True
    return out


def carve(down, z, area=None, most=None):
    """A bed that falls downstream along each stem of the river, cut no more than `carve_max_m` below the terrain of its own pixel.

    Pixels are in order, upstream first. `area` is the ground drained at each pixel: where rivers join, only the largest
    branch coming in may set the bed below the join, and a smaller branch is lifted at its mouth to the bed it joins, so a
    pit on a feeder cannot pull a mainstem down to it. Where one stem's own terrain climbs by more than `carve_max_m` above
    the bed cut along it -- a mapped line running uphill, against its arrow -- the bed climbs with the terrain instead, and
    rises downstream there alone (landsim rivers.py, bounded so the fault stays on its own stem). `most`: another bound, m, than `carve_max_m`."""
    down, z = np.asarray(down), np.asarray(z, "float64")
    if area is not None and np.shape(area) != z.shape:
        raise ValueError("area must have one value a pixel, as z does")
    return _carve(down, z, z if area is None else np.asarray(area, "float64"), area is not None, P["carve_max_m"] if most is None else most)


@nb.njit(cache=True)
def _slope(cell, down, z, nx, res, span, floor):
    out = np.empty(cell.size, np.float32)
    for i in range(cell.size):
        j, far = i, 0.0
        while far < span[i] and down[j] >= 0:
            a, b = cell[j], cell[down[j]]
            far += res if (a // nx == b // nx or a % nx == b % nx) else res * np.sqrt(2.0)
            j = down[j]
        out[i] = max((z[i] - z[j]) / far, floor) if far > 0 else floor
    return out


@nb.njit(cache=True)
def _reach(down):
    """A number for each stretch between two joins."""
    n = down.size
    into = np.zeros(n, np.int32)
    for i in range(n):
        if down[i] >= 0:
            into[down[i]] += 1
    out, last = np.full(n, -1, np.int32), 0
    for i in range(n):
        if out[i] < 0:
            out[i] = last
            last += 1
        d = down[i]
        if d >= 0 and into[d] == 1:
            out[d] = out[i]
    return out


def width(flow, mean):
    """Water width (m) at `flow`, m3/s, of a river whose mean flow is `mean`."""
    mean = np.maximum(mean, 1e-9)
    return P["width_at_mean"] * mean ** P["width_exp"] * (np.maximum(flow, 0) / mean) ** P["station_width_exp"]


def _section_width(section_m):
    section = np.asarray(section_m, float)
    if np.any(section <= 0) or np.any(np.isinf(section)):
        raise ValueError("section width must be positive and finite or NaN")
    return section


def survey_width(mean, area_km2, mapped_m=None, *, section_m=None, line_match=None):
    """Typical wetted width (m) for habitat surveys, given mean flow (m3/s) and drained area.

    mapped_m is twice the water polygon area over bank length within 100 m of the
    site (experiments/survey_banks.py). Alternatively, section_m is the median
    perpendicular width of the mapped reach (experiments/reach_width.py,
    100 m radius, 25 m match). Crossings reaching either end of the 200 m
    cut are discarded. Supply only one measure. Where section_m is missing
    (NaN), set line_match for a mapped stream line within 25 m to use the
    line fit. Without section_m, every true line_match uses that fit, even
    where a section could be measured. Other missing widths use the general flow and area fit.
    """
    mean, area = np.asarray(mean, float), np.asarray(area_km2, float)
    if np.any(area <= 0) or np.any(mean < 0):
        raise ValueError("survey width needs positive area and non-negative mean flow")
    specific = mean / area
    plain = np.exp(P["survey_intercept"]) * mean ** P["survey_flow_exp"] * specific ** P["survey_specific_exp"]
    if line_match is not None:
        line = np.asarray(line_match)
        if line.dtype != bool:
            raise ValueError("line_match must be boolean")
        if mapped_m is not None:
            raise ValueError("line_match needs the cross-section method")
        plain = np.where(line, plain * P["line_scale"], plain)
    if section_m is not None:
        if mapped_m is not None:
            raise ValueError("supply only one of mapped_m and section_m")
        section = _section_width(section_m)
        adjusted = np.exp(P["section_intercept"]) * mean ** P["section_flow_exp"] * specific ** P["section_specific_exp"] * section ** P["section_width_exp"]
        return np.where(np.isnan(section), plain, adjusted)
    if mapped_m is None:
        return plain
    mapped = np.asarray(mapped_m, float)
    if np.any(mapped <= 0) or np.any(np.isinf(mapped)):
        raise ValueError("mapped width must be positive and finite or NaN")
    adjusted = np.exp(P["mapped_intercept"]) * mean ** P["mapped_flow_exp"] * specific ** P["mapped_specific_exp"] * mapped ** P["mapped_width_exp"]
    return np.where(np.isnan(mapped), plain, adjusted)


def bankfull_width(mean):
    """Bankfull width (m) of a river whose mean flow is `mean`, m3/s, fitted to least-modified English RHS build sites."""
    mean = np.asarray(mean, float)
    return P["bankfull_at_mean"] * np.maximum(mean, 0.0) ** P["bankfull_exp"]


def flood_days(bare_chalk, runoff_mm, floodplain=None) -> dict[str, np.ndarray]:
    """Days a year a river stands over its 1.5-year natural bank, from basin bare-chalk share, mean annual runoff (mm/yr),
    and optional basin floodplain share (capped at `flood_days_floodplain_cap`). Returns days, longest unbroken flood,
    wettest year of ten, and October-to-March share (experiments/river_width_floods.yaml)."""
    bc = np.asarray(bare_chalk, float)
    runoff = np.asarray(runoff_mm, float)
    fp = np.full_like(bc, P["flood_days_floodplain_default"], dtype=float) if floodplain is None else np.asarray(floodplain, float)
    if not (np.all((0 <= bc) & (bc <= 1)) and np.all(runoff > 0) and np.all((0 <= fp) & (fp <= 1))):
        raise ValueError("need bare_chalk and floodplain shares in [0, 1] and positive runoff_mm")
    days = np.exp(
        P["flood_days_intercept"]
        + P["flood_days_bare_chalk"] * bc
        + P["flood_days_runoff_exp"] * np.log(np.maximum(runoff, P["flood_days_runoff_floor"]))
        + P["flood_days_floodplain"] * np.minimum(fp, P["flood_days_floodplain_cap"])
    )
    return {
        "days": days,
        "longest": P["flood_longest_share"] * days,
        "wet_year": P["flood_wet_year_mult"] * days,
        "winter": np.full(np.shape(days), P["flood_winter_share"]),
    }


def depth(flow, mean, slope, at: str = "run", *, summer: bool = False, section_m=None):
    """Depth (m) of the water along a `run`, or over the nearest `riffle`, the shallow place between two of them.

    summer=True uses separate May to September fits for reaches without reported
    ponding. Supply positive slope and select the season yourself. Neither
    section estimates the minimum depth along a crossing.

    For summer riffles only, section_m tries the mapped crossing width
    defined in survey_width (NaN keeps the ordinary fit). Experimental,
    it lost six hits on spent sites (experiments/mapped_depth.yaml).
    """
    mean = np.maximum(mean, 1e-9)
    if section_m is not None and not (summer and at == "riffle"):
        raise ValueError("section_m needs a summer riffle")
    if summer:
        station = (np.maximum(flow, 0) / mean) ** P["station_depth_exp"]
        run = np.exp(P["summer_run_log"]) * mean ** P["summer_run_flow"] * slope ** P["summer_run_slope"]
        if at == "run":
            return station * run
        if at != "riffle":
            raise KeyError(at)
        riffle = np.exp(P["summer_riffle_log"]) * mean ** P["summer_riffle_flow"] * slope ** P["summer_riffle_slope"]
        if section_m is not None:
            section = _section_width(section_m)
            mapped = np.exp(P["mapped_riffle_log"]) * mean ** P["mapped_riffle_flow"] * slope ** P["mapped_riffle_slope"] * section ** P["mapped_riffle_width"]
            riffle = np.where(np.isnan(section), riffle, mapped)
        return station * np.minimum(run, riffle)
    d = P["run_at_mean"] * mean ** P["depth_exp"] * slope ** P["depth_slope_exp"] * (np.maximum(flow, 0) / mean) ** P["station_depth_exp"]
    return d * {"run": 1.0, "riffle": P["riffle_share"]}[at]


def speed(flow, mean, slope, at: str = "run", *, summer: bool = False, section_m=None):
    """Mean speed, m/s: the flow over width and depth."""
    a = width(flow, mean) * depth(flow, mean, slope, at, summer=summer, section_m=section_m)
    return np.where(a > 0, flow / np.maximum(a, 1e-12), 0.0)


@dataclass
class Network:
    """Channel pixels, each before the one downstream of it."""

    cell: np.ndarray  # flat index on the grid of `bounds` at RES
    down: np.ndarray  # index into these arrays, -1 where the river leaves
    area_km2: np.ndarray
    z: np.ndarray  # water surface, m: the bed `carve` makes of `floor`, falling downstream along each stem
    floor: np.ndarray  # the terrain as given at the same pixel, m: on 50 m pixels wider than the river, mostly its bank
    slope: np.ndarray
    reach: np.ndarray
    flow: np.ndarray  # (n, 12) mean of each month of an average year of 1981 to 2010, m3/s
    bounds: tuple
    complete: bool = True  # False if rivers may enter the box from outside

    @property
    def shape(self):
        x0, y0, x1, y1 = self.bounds
        return round((y1 - y0) / RES), round((x1 - x0) / RES)

    @property
    def mean(self):
        return self.flow.mean(1)

    @property
    def x(self):
        return self.bounds[0] + (self.cell % self.shape[1] + 0.5) * RES

    @property
    def y(self):
        return self.bounds[3] - (self.cell // self.shape[1] + 0.5) * RES

    def width(self, flow=None):
        return width(self.flow if flow is None else flow, self._mean(flow))

    def survey_width(self, mapped_m=None, *, section_m=None, line_match=None):
        """Typical wetted width (m) on a habitat survey, one per pixel. Use width() for monthly hydraulics."""
        return survey_width(self.mean, self.area_km2, mapped_m, section_m=section_m, line_match=line_match)

    def bankfull_width(self):
        return bankfull_width(self.mean)

    def depth(self, flow=None, at: str = "run", *, summer: bool = False, section_m=None):
        """With summer=True the May to September fit applies to every supplied flow, all twelve months if omitted."""
        m = self._mean(flow)
        if m.ndim == 2 and np.ndim(section_m) == 1:
            section_m = np.asarray(section_m)[:, None]
        return depth(self.flow if flow is None else flow, m, self.slope if m.ndim == 1 else self.slope[:, None], at, summer=summer, section_m=section_m)

    def speed(self, flow=None, at: str = "run", *, summer: bool = False, section_m=None):
        """With summer=True the May to September fit applies to every supplied flow, all twelve months if omitted."""
        m = self._mean(flow)
        if m.ndim == 2 and np.ndim(section_m) == 1:
            section_m = np.asarray(section_m)[:, None]
        return speed(self.flow if flow is None else flow, m, self.slope if m.ndim == 1 else self.slope[:, None], at, summer=summer, section_m=section_m)

    def _mean(self, flow):
        return self.mean[:, None] if flow is None or np.ndim(flow) == 2 else self.mean

    def name(self) -> str:
        """Eight letters that change when any line, bed or flow does."""
        h = hashlib.sha256()
        for f in fields(self):
            h.update(np.ascontiguousarray(getattr(self, f.name)).tobytes())
        return h.hexdigest()[:8]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("bounds", "complete")},
                            about=json.dumps({"bounds": self.bounds, "complete": self.complete, "params": PARAMS}))

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            about = json.loads(str(z["about"]))
            return cls(**{k: z[k] for k in z.files if k != "about"}, bounds=tuple(about["bounds"]), complete=about["complete"])


def waiting_rock(bedrock, superficial) -> np.ndarray:
    """Which of WAITS each cell's rock and loose cover (classes of sources.ground) belongs to."""
    bed, sup = np.nan_to_num(bedrock).astype(int), np.nan_to_num(superficial).astype(int)
    return np.select([bed == 1, bed == 2, np.isin(bed, (3, 6, 15)) | np.isin(sup, (2, 5, 8, 10))], [0, 1, 2], 3)


def wait(monthly, days):
    """`monthly` (..., 12) after a store that empties by 1 - exp(-t / days), in an average year repeated for ever. The year's sum is kept.
    Each month's water goes in at the start of the month, so it waits less than `days` in the mean: 107 for 122, 32 for 45. The shares
    and days of WAITS and RECORDED were fitted with this sum. Do not set them beside days from river falls or the engine's table."""
    r = np.exp(-YEAR_DAYS / 12 / days)
    return sum((1 - r) * r**k * np.roll(monthly, k, -1) for k in range(12)) / (1 - r**12)


@nb.njit(cache=True)
def _at_sea(down, open_, most):
    """Pixels on a run of `most` or more that are all `open_`, or on a shorter one that ends the river."""
    n = down.size
    above, below = np.zeros(n, np.int32), np.zeros(n, np.int32)  # length of the run up to and from each pixel, itself counted in both
    for i in range(n):
        if open_[i]:
            above[i] += 1
            if down[i] >= 0:
                above[down[i]] = max(above[down[i]], above[i])
        else:
            above[i] = 0
    for i in range(n - 1, -1, -1):
        if open_[i]:
            below[i] = most if down[i] < 0 else min(1 + below[down[i]], most)
    return open_ & (above + below > most)


def ashore(n: Network, courses) -> Network:
    """The network without its ends at sea. The terrain holds the sea as flat ground at or under 0 m, and rivers run on over it. A kilometre or more
    at or under 0 m with no mapped river beside it is sea, as is any such end. Drained land under sea level keeps its mapped rivers."""
    from scipy.ndimage import binary_dilation

    near = binary_dilation(courses, np.ones((3, 3), bool)).ravel()[n.cell]
    keep = ~_at_sea(n.down, (n.floor <= 0) & ~near, round(1000 / RES))
    number = np.where(keep, np.cumsum(keep) - 1, -1).astype(np.int32)
    down = np.where(n.down >= 0, number[n.down], -1)[keep].astype(np.int32)
    return Network(**{f.name: getattr(n, f.name)[keep] for f in fields(n) if f.name not in ("down", "bounds", "complete")}, down=down, bounds=n.bounds, complete=n.complete)


def map_soil(n: int, elevation=None, hill_lift=None):
    """`n` places on the one soil of the river map, silt loam 1 m deep."""
    from .engine import Places

    one = np.ones((n, 1))
    return Places([str(i) for i in range(n)], ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam"), elevation=elevation, hill_lift=hill_lift)


def soil_runoff(tas, pr, pet, years: tuple | None = None, settle: int = 3, table: str = "off", elevation=None, hill_lift=None, **rules) -> np.ndarray:
    """Water that leaves the soil of each cell by month, mm, (cells, 12), by the engine under grass: in the average year, or as the mean of
    `years`, the pair `sources.records.haduk_years` gives. With the engine's `table` "simple" it has waited there already."""
    from .engine import Engine

    elev = None if elevation is None else np.asarray(elevation, float)
    lift = None if hill_lift is None else np.asarray(hill_lift, float)
    e = Engine(map_soil(len(tas), elev, lift), ["fine"], [table], ["off"], cover="grass", **rules)
    out, at, off = np.zeros((len(tas), 12)), *(years or (None, None))
    n = 1 if off is None else len(off["tas"])
    for y in range(-settle, n):
        for m in range(12):
            t, r, d = tas[:, m], pr[:, m], pet[:, m]
            if off is not None:
                t, r, d = t + off["tas"][max(y, 0)][at, m], r * off["pr"][max(y, 0)][at, m], d * off["pet"][max(y, 0)][at, m]
            before = e.books[0, :, 3].copy()
            e.month(t[None], r[None], d[None])
            if y >= 0:
                out[:, m] += (e.books[0, :, 3] - before) / n
    return out


def monthly_runoff(tas, pr, pet, **how) -> np.ndarray:
    """The months of `soil_runoff`, scaled to the year's `habitat.runoff`, which is nearer the gauges (experiments/two_balances.yaml)."""
    return to_year(soil_runoff(tas, pr, pet, **how), habitat.runoff(pr, pet))


def to_year(months, year) -> np.ndarray:
    total = months.sum(1, keepdims=True)
    return np.where(total > 0, months / np.maximum(total, 1e-9), 1 / 12) * year[:, None]


def directions(z, courses) -> np.ndarray:
    """Which way each pixel drains (D8 codes), mapped rivers first. `courses` marks them, or is the `Ways` they run
    (`sources.ground.river_ways`)."""
    from pyflwdir import dem

    burnt = habitat.carve(np.asarray(z, "float32"), courses)
    burnt = np.where(np.isfinite(burnt), burnt, habitat.NODATA).astype("float32")
    d8 = dem.fill_depressions(burnt, nodata=habitat.NODATA)[1]
    return habitat.steer(d8, z, courses) if hasattr(courses, "level") else d8


def network(z, d8, runoff, bounds, f: int, complete: bool = True, chalk=None, beds: str = "stem") -> Network:
    """z and `directions` on RES pixels; `runoff` mm a month, (12, cells down, cells across), cells of f pixels. `chalk`: which
    cells are bare chalk, where channels start lower down (habitat.channel_share). `beds`: one of BEDS, as in `cut`."""
    land = np.isfinite(z)
    km2 = RES * RES / 1e6
    share = habitat.channel_share(np.zeros(runoff.shape[1:], bool) if chalk is None else chalk)
    count, keep, visited = _gather(d8, land, share * km2, f)
    cell, down, number = _links(d8, keep, visited)
    area = count.ravel()[cell] * km2
    del count, keep, visited, land, d8
    o = _order(down)
    months = np.ascontiguousarray(runoff.transpose(1, 2, 0), dtype=np.float64)
    flow = _runoff(number, months, f, down, o)
    flow *= RES * RES / 1e3 / (YEAR_S / 12)
    del number
    where = np.empty(o.size, np.int32)
    where[o] = np.arange(o.size)
    cell, down, area, flow = cell[o], np.where(down[o] >= 0, where[down[o]], -1).astype(np.int32), area[o], flow[o]
    raw = z.ravel()[cell].astype("float64")
    bed = carve(down, raw, area) if beds == "stem" else carve(down, raw, most=np.inf)
    span = np.clip(P["slope_widths"] * habitat.P["width_coef"] * np.sqrt(habitat.P["bankfull_x_mean"] * flow.mean(1)), P["slope_min_m"], P["slope_max_m"])
    nx = z.shape[1]
    return Network(cell, down, area.astype("float32"), bed.astype("float32"), raw.astype("float32"), _slope(cell, down, bed, nx, RES, span, P["slope_floor"]), _reach(down), flow.astype("float32"),
                   tuple(bounds), complete)


def cut(raw, bounds=BRITAIN, log=print, kept: Path | None = None, waits: str = USUAL_WAIT, follow: str = "arrows", coast: str = USUAL_COAST, beds: str = "stem") -> Network:
    """The network of a box of Great Britain, from OS Terrain 50, OS Open Rivers, HadUK-Grid and BGS 625k. `kept` is a file to keep
    the flow directions in, the slow part: with it, a second run for new weather is quick.
    `waits` "recorded" runs the thirty years 1981 to 2010 on evaporation from sun, damp, wind and warmth; "once" one average year on evaporation
    from warmth. `follow` "terrain" cuts every mapped river equally deep, as before
    2026-12-23, and low rivers may then run against the map's arrows.
    `coast`: what falls on land past the end of the Met Office's grids. "flat" lets 300 mm a year run off it, whatever its weather; "carried" gives it warmth, rain
    and evaporation from the nearest land, as the store has them (experiments/coast_air.yaml).
    `beds` "lowest" sets each bed no higher than any above it, on whatever feeder, as before 2026-12-30 (experiments/carve_pits.yaml). `coast` "flat" with
    `beds` "lowest" gives britain-recorded-3f8ee24f, the published lines."""
    from .cut import climate_fields, plan_sources
    from .sources.climate import beside_the_sea, sunny, sunny_land
    from .sources.ground import bare_chalk, bgs625k, river_courses, river_ways
    from .sources.records import haduk_years
    from .sources.terrain import os_terrain50
    from .split import stages

    if waits not in WAITING:
        raise ValueError(f"waits is one of {', '.join(WAITING)}, not {waits!r}")
    if follow not in ("arrows", "terrain"):
        raise ValueError(f"follow is arrows or terrain, not {follow!r}")
    if coast not in COASTS:
        raise ValueError(f"coast is one of {', '.join(COASTS)}, not {coast!r}")
    if beds not in BEDS:
        raise ValueError(f"beds is one of {', '.join(BEDS)}, not {beds!r}")
    shares, days = WAITING[waits]
    say = stages(log)
    fine, cells = Grid("EPSG:27700", RES, *bounds), Grid("EPSG:27700", 1000.0, *bounds)
    z = os_terrain50(raw, fine).astype("float32")
    say("terrain")
    high, land = block_mean(np.nan_to_num(z).astype(float), round(1000 / RES)), block_mean((z > 0).astype(float), round(1000 / RES)) > 0  # at or under 0 m it is sea, as in `ashore`
    clim, _ = climate_fields(raw, cells, plan_sources(cells, None, {"climate": ["hadukgrid"]})[1], (land, high) if coast == "carried" else None)
    years, off = None, land & ~np.isfinite(clim["dtr"]).all(-1)  # `dtr` is not carried by climate_fields: these squares are past the grids' end
    if waits == "recorded":
        clim["pet"] = sunny(raw, cells, high) if coast == "flat" else sunny_land(raw, cells, high, land)[0]
        if coast == "carried" and off.any():
            clim["dtr"][off] = beside_the_sea(raw, cells, off, high, ("dtr",))["dtr"]
    ok = np.isfinite(clim["pr"]).all(-1) & np.isfinite(clim["pet"]).all(-1) & np.isfinite(clim["tas"]).all(-1)
    row, col = np.concatenate([np.argwhere(ok & ~off), np.argwhere(ok & off)]).T  # carried squares last: haduk_years takes a cell's daily range from the first it is given
    if waits == "recorded":
        years = haduk_years(raw, bounds[0] + 1000 * col + 500.0, bounds[3] - 1000 * row - 500.0, clim["dtr"][row, col].astype(float), **({} if coast == "flat" else {"reach": np.inf}))  # as far as the rest is carried
    runoff = np.full((*cells.shape, 12), habitat.P["runoff_unknown_mm"] / 12)
    air = [clim[k][row, col].astype(float) for k in ("tas", "pr", "pet")]
    soil, whole = soil_runoff(*air, years=years), habitat.runoff(*air[1:])
    runoff[row, col] = to_year(soil, whole)
    more = whole - soil.sum(1)
    say(f"the engine's soil loses {np.mean(more):+.0f} mm a year more than the river map's formula, {np.percentile(more, 10):+.0f} to {np.percentile(more, 90):+.0f} in eight squares of ten")
    rock = bgs625k(raw, cells)
    share = np.array(list(shares.values()))[waiting_rock(rock["bedrock_class"], rock["superficial_class"])][..., None]
    runoff = (1 - share) * runoff + share * wait(runoff, days)
    say("runoff by month")
    courses = river_courses(raw, fine)
    if kept is None or not kept.exists():
        d8 = directions(z, river_ways(raw, fine, z) if follow == "arrows" else courses)
        if kept is not None:
            np.save(kept, d8)
    else:
        d8 = np.load(kept)
    say("flow directions")
    n = network(z, d8, np.moveaxis(runoff, -1, 0), bounds, round(1000 / RES), complete=tuple(bounds) == BRITAIN, chalk=bare_chalk(rock), beds=beds)
    n = ashore(n, courses)
    say(f"{n.cell.size} channel pixels")
    return n


def main(argv: list[str] | None = None):
    from .sources import Raw

    ap = argparse.ArgumentParser(prog="python -m wold.rivers")
    ap.add_argument("out", type=Path)
    ap.add_argument("box", type=int, nargs="*")
    ap.add_argument("--waits", choices=WAITING, default=USUAL_WAIT)
    ap.add_argument("--coast", choices=COASTS, default=USUAL_COAST)
    ap.add_argument("--beds", choices=BEDS, default="stem")
    a = ap.parse_args(argv)
    if len(a.box) not in (0, 4):
        ap.error("a box is XMIN YMIN XMAX YMAX")
    box, out = tuple(a.box) or BRITAIN, a.out
    if out.suffix == ".npz":
        if out.exists():
            sys.exit(f"{out} exists, and others may be reading it. Give another name")
        out.parent.mkdir(parents=True, exist_ok=True)
        return cut(Raw.default(download=False), box, kept=out.with_suffix(".d8.npy"), waits=a.waits, coast=a.coast, beds=a.beds).save(out)
    n = cut(Raw.default(download=False), box, waits=a.waits, coast=a.coast, beds=a.beds)
    out /= f"{'britain' if box == BRITAIN else 'box'}-{n.name()}.npz"
    if not out.exists():
        n.save(out)
    print(out.name)


if __name__ == "__main__":
    main()
