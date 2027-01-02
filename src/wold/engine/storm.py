"""The strongest 3-second gust of each year, m/s at 10 m over open ground.

One draw a year covers the whole map: it says how rare that year's worst storm is. Each place turns it into a gust by its
region and by how far its ground stands into the wind. No wind direction, shelter by hills, or link with that year's rain. For a map
some tens of kilometres across; a storm that strikes one end of Britain and spares the other needs footprints.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .params import VALUE

# 50-year 10-minute mean wind, m/s, at 10 m over open ground at sea level, at each corner of the National Grid's 100 km
# squares: rows from northing 0 to 1200 km, columns from easting 0 to 600 km. Read by eye, to about 0.3, off the wind map
# of the UK National Annex to BS EN 1991-1-4 as SCI P394 figure 5.1 prints it.
WIND_MAP = np.array([
    [26.0, 25.0, 24.1, 23.0, 22.4, 22.2, 22.7],
    [25.6, 24.65, 24.0, 22.8, 21.9, 21.8, 22.0],
    [25.3, 24.7, 24.0, 22.75, 21.6, 21.5, 22.0],
    [25.3, 24.8, 24.15, 22.9, 21.8, 21.7, 22.0],
    [25.6, 25.4, 24.9, 23.6, 22.5, 22.2, 22.3],
    [26.2, 26.0, 25.3, 24.3, 23.35, 22.95, 23.1],
    [27.5, 26.7, 25.9, 24.6, 24.05, 23.9, 24.0],
    [28.6, 28.1, 26.5, 24.95, 24.75, 25.05, 25.05],
    [30.2, 29.45, 27.6, 26.3, 25.9, 26.6, 26.6],
    [30.8, 30.0, 28.7, 27.5, 27.45, 27.8, 27.8],
    [30.8, 30.2, 29.35, 29.0, 28.9, 28.75, 28.75],
    [31.0, 30.6, 30.0, 30.0, 29.95, 29.95, 29.95],
    [31.5, 31.3, 31.1, 30.7, 30.6, 30.5, 30.5],
])  # fmt: skip
GRID_M = 100_000
STORM_WINDS = (180, 210, 240, 270, 300, 330)  # degrees the wind comes from
HILL_REACH_M = 25_000
# BS 6399-2:1997 table 4, factor S_b at 10 m over country terrain by closest distance to the sea (km), relative to >=100 km inland.
COAST_KM = np.array([2.0, 10.0, 100.0])
COAST_EXPOSURE = np.array([1.78, 1.73, 1.62]) / 1.62


def region(x, y) -> np.ndarray:
    """The map's wind at a place on the British National Grid (m), linear between corners."""
    x, y = np.broadcast_arrays(np.asarray(x, float) / GRID_M, np.asarray(y, float) / GRID_M)
    rows, columns = WIND_MAP.shape
    if not np.all((x >= 0) & (x <= columns - 1) & (y >= 0) & (y <= rows - 1)):
        raise ValueError("storms are built for Great Britain only: a place lies off the National Grid")
    south, west = np.minimum(y.astype(int), rows - 2), np.minimum(x.astype(int), columns - 2)
    up, along = y - south, x - west  # shares of the way to the next corner
    row = lambda k: (1 - along) * WIND_MAP[k, west] + along * WIND_MAP[k, west + 1]  # noqa: E731
    return (1 - up) * row(south) + up * row(south + 1)


def near_sea(distance_km: ArrayLike) -> np.ndarray:
    """Coastal exposure multiplier at 10 m over flat country terrain, relative to >=100 km inland (BS 6399-2:1997 table 4).
    Interpolated linearly in log10(distance), clamped at 2 km (open coast, 1.099) and 100 km (inland, 1.000)."""
    d = np.asarray(distance_km, float)
    if np.any(d < 0):
        raise ValueError("distance_km must be non-negative")
    return np.asarray(np.interp(np.log10(np.clip(d, COAST_KM[0], COAST_KM[-1])), np.log10(COAST_KM), COAST_EXPOSURE), float)


def fifty_year_gust(x: ArrayLike, y: ArrayLike, lift: ArrayLike, rise: float | None = None, *, coast_km: ArrayLike | None = None, shelter: float = 0.0, shake_wind: float | None = None) -> np.ndarray:
    """The gust passed on average once in 50 years where the ground stands `lift` into the wind (`lift`, a store's hill_lift).
    `rise` is the wind over low ground against the UK map (default `gust_rise`, or 1.0 when opt-in `coast_km` supplies
    distance to the sea in km through `near_sea`). `shelter` caps the fractional loss of mean wind from negative lift.
    By default turbulence adds the same share of the mean wind in every region. With `shake_wind` (m/s on the wind map)
    it adds the same speed in every region, that of a place with this mean wind, so gusts differ less across Britain;
    any coastal exposure then scales the mean-wind part and leaves that fixed turbulence speed unchanged."""
    scale = rise if rise is not None else VALUE["gust_rise"] if coast_km is None else 1.0
    wind = region(x, y)
    if shake_wind is None:
        gust = VALUE["gust_factor"] * scale * wind * on_hill(lift, shelter=shelter)
        return gust if coast_km is None else gust * near_sea(coast_km)
    if not (np.isfinite(shake_wind) and shake_wind > 0):
        raise ValueError("shake_wind must be a wind speed above zero")
    if not 0 <= shelter <= 1:
        raise ValueError("shelter must be a fraction between zero and one")
    shake = VALUE["gust_shake"]
    sea = 1.0 if coast_km is None else near_sea(coast_km)
    hill = np.clip(VALUE["hill_shear"] * np.asarray(lift, float), -shelter, VALUE["hill_most"])
    return VALUE["gust_factor"] * scale * (wind * sea * (1 + hill) + shake * shake_wind) / (1 + shake)


def fifty_year_gust_by_altitude(x, y, height) -> np.ndarray:
    """The same by the UK building code's rule: a tenth of a per cent more for each metre above the sea. The default before 2026-12-23."""
    height = np.maximum(np.asarray(height, float), 0.0)
    return VALUE["gust_factor"] * region(x, y) * (1 + VALUE["gust_height"] * height)


def lift(z, step: float) -> np.ndarray:
    """How far each square of a height map stands into the wind: the share a hill adds to it, before the wind's shear near the
    ground doubles that. Linear theory: the map filtered by (k.w)^2 / |k|, mean over the storm winds. h / L at the crest of a
    ridge h / (1 + (x / L)^2), 0.79 h / L on a round hill. `z` in metres on square cells, north up, with 25 km of land or
    sea all round the squares that are wanted; cells of 500 m at most."""
    z = np.asarray(z, float)
    if min(z.shape) * step < 2 * HILL_REACH_M:
        raise ValueError(f"the height map must reach {HILL_REACH_M / 1000:.0f} km each way")
    edge = [np.hanning(n + 2)[1:-1] ** 0.25 for n in z.shape]  # to nothing at the border, flat within
    ky, kx = np.meshgrid(-2 * np.pi * np.fft.fftfreq(z.shape[0], step), 2 * np.pi * np.fft.fftfreq(z.shape[1], step), indexing="ij")
    size = np.hypot(kx, ky)
    size[0, 0] = 1.0
    along = np.mean([(kx * np.sin(a) + ky * np.cos(a)) ** 2 for a in np.radians(STORM_WINDS)], 0)
    return np.fft.ifft2(np.fft.fft2((z - z.mean()) * np.outer(*edge)) * along / size).real


def on_hill(lift, *, shelter: float = 0.0) -> np.ndarray:
    """The gust on a hill over that on flat land. The hill adds the same speed to the gust as to the mean wind, and negative lift
    can reduce the mean wind by up to `shelter` (zero by default)."""
    if not 0 <= shelter <= 1:
        raise ValueError("shelter must be a fraction between zero and one")
    shake = VALUE["gust_shake"]
    return (np.clip(VALUE["hill_shear"] * np.asarray(lift, float), -shelter, VALUE["hill_most"]) + 1 + shake) / (1 + shake)


def rarity(seed: int, years: int) -> np.ndarray:
    """How rare each model year's worst storm is: its place, 0 to 1, among all years. Drawn apart from the weather."""
    return np.random.default_rng([seed, *b"storm"]).random(years)


def gust(fifty: ArrayLike, rare: ArrayLike) -> np.ndarray:
    """That year's strongest gust from the 50-year one: a Gumbel curve whose scale is a fixed share of the 50-year gust."""
    wait = lambda p: -np.log(-np.log(p))  # noqa: E731
    return np.asarray(fifty) * (1 + VALUE["gust_spread"] * (wait(np.asarray(rare)) - wait(1 - 1 / 50)))


def heights(elevation, over_stream, area) -> np.ndarray:
    """Height above the sea of each habitat of a place: the cell's mean, moved by how far the habitat stands above or below
    the cell's mean height over its streams. Arrays are (places,) and (places, habitats); a missing habitat gets the mean."""
    area = np.asarray(area, float)
    over = np.where((area > 0) & np.isfinite(over_stream), over_stream, 0.0)
    mean = (over * area).sum(-1, keepdims=True) / area.sum(-1, keepdims=True)
    return np.asarray(elevation, float)[..., None] + np.where(area > 0, over - mean, 0.0)


def rise_from_peaks(peaks: ArrayLike, unit_fifty: ArrayLike, *, fit_tail: bool = False, weights: ArrayLike | None = None) -> float:
    """Estimate the storm level for a period from yearly maxima at reference stations.

    Give a year by station array of gusts (m/s, NaN for missing) and each station's
    fifty_year_gust at rise=1 with the intended shelter. Every year needs a report.
    Use the result as gust_rise for the period, keeping the model's yearly spread.
    Each year counts once however many stations reported that year.
    Optional positive station weights are normalised separately for each
    year and each pair of years, using only the stations reporting in both.
    With fit_tail, match the Gumbel 50-year return level using the observed
    second L-moment. Each pair of years with common stations counts once.
    The simulated curve still uses the standard spread below and above it.
    """
    observed, unit = np.asarray(peaks, float), np.asarray(unit_fifty, float)
    if observed.ndim != 2 or not observed.size or unit.shape != (observed.shape[1],):
        raise ValueError("expected years by stations and one reference gust per station")
    if not np.all(np.isfinite(unit) & (unit > 0)) or np.any(np.isinf(observed) | (observed <= 0)):
        raise ValueError("gusts must be finite and positive or missing observations")
    if np.isnan(observed).all(axis=1).any():
        raise ValueError("each year needs at least one observed gust")
    weight = np.ones_like(unit) if weights is None else np.asarray(weights, float)
    if weight.shape != unit.shape or not np.all(np.isfinite(weight) & (weight > 0)):
        raise ValueError("expected one finite positive weight per station")

    def means(values):
        # Missing reports contribute neither a peak nor a weight.
        totals = np.where(np.isfinite(values), weight, 0.).sum(axis=1)
        use = totals > 0
        return np.nansum(values[use] * weight, axis=1) / totals[use]

    if fit_tail:
        # L2 is half the mean absolute difference. Compare a station only
        # with itself so changes of station do not look like storm variation.
        scaled = observed / unit
        total, pairs = 0., 0
        for i, row in enumerate(scaled):
            differences = np.abs(scaled[:i] - row)
            paired = means(differences)
            total += paired.sum()
            pairs += paired.size
        if not pairs:
            raise ValueError("fitting the tail needs a station reporting in two years")
        scale = total / (2 * pairs * np.log(2))
        return float(means(scaled).mean() + scale * (-np.log(-np.log(1 - 1 / 50)) - np.euler_gamma))
    # The standard Gumbel has mean Euler's constant. Evaluate the existing
    # affine gust rule at the corresponding probability to get its mean.
    expected = gust(unit, np.exp(-np.exp(-np.euler_gamma)))
    return float(means(observed / expected).mean())
