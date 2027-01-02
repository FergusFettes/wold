"""The ground of a small window on cells finer than a square kilometre: the water of `exchange.MapGround`, worked by the square, laid on the cells of a finer store by kind of
ground. Climate, slopes, soils, storms and shore are the cells' own. Ground water passes within a square and not between cells, so finer water would be worse, not better
(experiments/cell_rivers.yaml)."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from .contract import by_name
from .engine import storm
from .engine.params import DAYS
from .exchange import (
    CELL_M,
    PEAT_BASE,
    Dealt,
    MapGround,
    Window,
    _told,
    aged,
    anchorage,
    gley_share,
    manifest_mark,
    read_memory,
    write_memory,
)
from .grid import block_mean
from .history.coast import Coast
from .history.coast import coast as shore_of
from .history.grown import CENTURY, Grown, lasting
from .history.peat import BOG_M
from .settings import mark
from .sources import Raw
from .sources.climate import DAYS as MONTHS
from .sources.climate import USUAL, asked_by
from .store import fetch, load_manifest

MATURE = 1000.0  # years; soil of this age is taken as old, as MapGround has all soil
LAPSE = np.array([-5.6, -6.4, -7.2, -7.0, -7.2, -7.3, -7.1, -6.7, -6.3, -6.2, -5.7, -5.5]) / 1000  # K a metre by month, within 10 km, in the store's own climate (experiments/cell_height.yaml)
FORESHORE = 0.01  # least fall of the sea floor off a shore, m a metre
BY_SQUARE = ("aet_pet_tm", "wetness", "water_depth")  # what each kind of ground takes from its square


def shares(slow: np.ndarray, free: np.ndarray, of: np.ndarray, squares: int, many: int) -> np.ndarray:
    """How much of each cell lies in each of the `many` equal parts of its square's free ground, lowest `slow` first: (cells, many), adding up to the cell's `free` ground.
    `slow`, (cells, pieces), orders equal pieces of a cell's free ground, as their slope does; nan counts as lowest. Cells of one speed share alike in the order they come."""
    cells, pieces = slow.shape
    v, piece, square = np.nan_to_num(slow, nan=0.0).ravel(), np.repeat(free / pieces, pieces), np.repeat(of, pieces)
    order = np.lexsort((v, square))
    piece, square = piece[order], square[order]
    total = np.bincount(square, piece, squares)
    before = np.concatenate([[0.0], np.cumsum(total)[:-1]])
    end = np.cumsum(piece)
    unit = np.maximum(total, 1e-30)[square] / many
    last, first = (end - before[square]) / unit, (end - piece - before[square]) / unit
    out = np.zeros((cells, many))
    for i in range(many):
        np.add.at(out[:, i], order // pieces, np.clip(np.minimum(last, i + 1) - np.maximum(first, i), 0, None) * unit)
    return out * (free / np.maximum(out.sum(1), 1e-30))[:, None]


class FineGround:
    """`squares`: the ground of whole squares of the national map that hold the window `bounds`, as a run of 1 km would have it, with its weather, peat, sea and rivers. `store`: a finer cut
    of the same window, its classes the same. It answers as `MapGround` does, on the cells of `store`.

    `climate`: the averages of each century on the cells, `aged(store, bounds, at, start)`, as of the squares; a cell over or under its square's height is put right by LAPSE. The years swing about them as they do about the squares'. Without it the store's own stand in every year. Its evaporation must be the squares'.
    A kind of ground that a cell has and its square has not takes the water of the nearest kind by wetness that the square has. On today's ground each cell takes its square's bog acidity by class, keeping its own base status elsewhere.
    A grown bog lies on the gentlest cells: each of the square's parts
    that is bog, slowest to drain first, takes the ground that holds the same place in the order of slope (experiments/bog_cells.yaml), so its area by square is that of the squares' run. Where the
    bog was grown on cells (Grown.cells) a cell is bog, whole, by its own peat, and has that depth; the water of open bog is the square's still.
    `coast`: land and sea on the cells by century (history.coast, with `res`); a cell goes whole. Land today that was sea is water till the sea leaves it; then its
    `soil_maturity` counts from nought, and a bog comes on it only after as long as its square's took to come from bare ground. Land that is sea today is not in the store and stays water.
    `storms`: a seed, as in MapGround, with the cells' own lift; give it here and not to `squares`. `gust_rise`, `gust_shelter` and `gust_shake_wind` shape its 50-year gust, as in MapGround."""

    @by_name
    def __init__(self, squares: MapGround, store: str | Path, bounds: Sequence[float], *, climate: Callable | None = None, coast: Coast | None = None, storms: int | None = None, gust_rise: float | None = None, gust_shelter: float = 0.0, gust_shake_wind: float | None = None):
        m = load_manifest(store, "open")
        res = m["res"]
        if any(v % CELL_M for v in bounds):
            raise ValueError("the window must be of whole square kilometres")
        if CELL_M % res or res >= CELL_M:
            raise ValueError(f"cells must fit in {CELL_M} m, not {res}")
        if squares.storms is not None or squares.under is not None or squares.grid.cell_m != CELL_M or squares._given["squares"] is not None:
            raise ValueError("the squares are to be of 1 km, without storms or a coast of their own: give those for the cells")
        if squares.grown is not None and not squares.parted:
            raise ValueError("peat must be grown in parts of a square, or cut in them by Grown.in_parts, to be laid on cells")
        theirs = squares.evaporation
        own = theirs if climate is None else getattr(climate, "evaporation", None)
        if theirs != own and None not in (theirs, own):
            raise ValueError(f"the squares have evaporation by {theirs} and the cells by {own}: give `climate`, aged(store, bounds, at, start, evaporation={theirs!r})")
        if (gust_rise is not None or gust_shelter or gust_shake_wind is not None) and storms is None:
            raise ValueError("`gust_rise`, `gust_shelter` and `gust_shake_wind` shape the gusts: give `storms`")
        if gust_rise is not None and not gust_rise > 0:
            raise ValueError("`gust_rise` is a multiple of the wind map, above none")
        if not 0 <= gust_shelter <= 1:
            raise ValueError("`gust_shelter` is the shelter of hollows, a fraction between none and one")
        self._given = {"squares": squares.settings(), "store": {"path": str(store), "mark": manifest_mark(store)}, "coast": None if coast is None else {"mark": mark(coast)}, "storms": storms, "bounds": [float(v) for v in bounds], **({"gust_rise": float(gust_rise)} if gust_rise is not None else {}), **({"gust_shelter": float(gust_shelter)} if gust_shelter else {}), **({"gust_shake_wind": float(gust_shake_wind)} if gust_shake_wind is not None else {})}
        self.under_squares, self.climate, self.coast, self.storms = squares, climate, coast, storms
        self.block, self.classes, self.pet_form = squares.block, squares.classes, squares.pet_form  # the drought index is the squares'
        f = fetch(bounds, "open", store).fields
        f = asked_by(f, _told(f, theirs, climate is not None))
        base = squares.classes[: len(squares.under_bog)] if squares.parted else squares.classes
        if [c["name"] for c in m["classes"]] != [c.name for c in base]:
            raise ValueError("the two stores name their classes differently")
        self.dry = np.array([not c.treeless for c in base])
        share = np.nan_to_num(f["site_fraction[class]"]).astype(float)
        land = (share[..., self.dry].sum(-1) > 0) & np.isfinite(f["pr"]).all(-1)
        west, south, east, north = m["bounds"]
        self.grid = Window(*land.shape, round((north - bounds[3]) / res), round((bounds[0] - west) / res), round((north - south) / res), round((east - west) / res), land, res)
        self.at = np.nonzero(land)
        self.of, self.strays = self._squares_of(bounds, res)
        self.area = share[self.at] / share[self.at].sum(-1, keepdims=True)
        there = squares.land_share[squares.at] if squares.parted else squares.share[squares.at]
        self.kind = self._kinds(there > 0, np.array([c.wetness for c in base]))
        self.lent = float((self.area * (self.kind != np.arange(len(base)))).sum() / self.area.sum())  # of the ground, how much takes another kind's water
        self.above = self._above(f["elevation"], land, res)
        self.fields = {k: f[k][self.at].astype(float) for k in ("tas", "pr", "pet")}
        self.fields["tas"] += self.above[:, None] * LAPSE
        self.water = np.zeros((*land.shape, len(self.classes)), "f4")
        self.sea_class = [c.treeless for c in self.classes].index(True)
        self.water[..., self.sea_class] = 1
        self.high = np.nan_to_num(f["elevation"]).astype("f4")
        self.own = {"soil_depth": np.nan_to_num(f["soil_depth[class]"][self.at]), "base_status": np.nan_to_num(f["base_status[class]"][self.at], nan=0.5)}
        self.gley = gley_share(f, self.at, None if squares.gley is None else squares.gley[self.of])
        if squares.mapped_bog is not None:
            self.own["base_status"][squares.mapped_bog[self.of]] = PEAT_BASE
        if squares.parted:
            free = (self.area * squares.under_bog).sum(1)
            slope = f["part_slope"][self.at] if "part_slope" in f else np.tan(np.radians(np.nan_to_num(f["slope"][self.at]))).reshape(-1, 1)
            self.free, self.parts = free, shares(np.asarray(slope, float), free, self.of, len(squares.at[0]), squares.grown.bog.shape[2])
        self.cell_bog = None
        if squares.parted and squares.grown.cells is not None:
            grown = squares.grown.cells
            if grown.res % res:
                raise ValueError(f"the bog was grown on cells of {grown.res:.0f} m, which cells of {res} m do not fit in")
            self.cell_peat = grown.on(bounds[0] + (self.at[1] + 0.5) * res, bounds[3] - (self.at[0] + 0.5) * res)
            self.cell_bog = lasting(self.cell_peat, BOG_M)
        self.dried = None
        if coast is not None:
            if squares.grown is None:
                raise ValueError("a coast that moves needs peat that grew, which tells the age")
            ages = np.arange(squares.grown.start, -1, -CENTURY)
            under, last = np.stack([coast.sea(a)[self.at] for a in ages]), np.full(len(self.of), np.inf)
            self.dried = {}
            for a, wet in zip(ages, under, strict=True):  # the last century, by then, that the sea had each cell; endless for one it never had
                last = np.where(wet, a, last)
                self.dried[int(a)] = last
        self.fifty = None
        if storms is not None:
            top, right = (storm.GRID_M * (n - 1) for n in storm.WIND_MAP.shape)
            x, y = bounds[0] + (self.at[1] + 0.5) * res, bounds[3] - (self.at[0] + 0.5) * res
            fifty = storm.fifty_year_gust(np.minimum(x, right)[:, None], np.minimum(y, top)[:, None], np.nan_to_num(f["hill_lift[class]"][self.at]), rise=gust_rise, shelter=gust_shelter, shake_wind=gust_shake_wind)
            if squares.parted:
                of = self.area * squares.under_bog
                fifty = np.c_[fifty, np.where(self.free > 0, (fifty * of).sum(1) / np.maximum(self.free, 1e-9), fifty.mean(1))]
            self.fifty = fifty
        self.sun = f["rsds"][self.at] if "rsds" in squares.slow else None
        self.slow, self.slow_of, self.areas, self.crowns = {}, None, self.area, {}

    @classmethod
    @by_name
    def through_time(cls, squares: Path, store: Path, bounds: Sequence[float], *, inputs: Path, bogs: Path, lines: Path, start: int, block: int = 10, steps: int = 4, seed: int = 1, peat: bool = True, raw: Raw | None = None, years: int | None = None, evaporation: str = USUAL, peat_evaporation: str | None = None, gust_rise: float | None = None, gust_shelter: float = 0.0, gust_shake_wind: float | None = None) -> "FineGround":
        """A window from `start` years ago to today: `squares` the national store and `store` the finer cut, with recorded years laid on each century's climate, peat from the two files of
        `wold peat` (`inputs`, `bogs`; whole squares are cut in parts; `peat` false: none anywhere), rivers from `lines`, and the shore, storms and years of `seed`. Needs the raw maps.
        `years`: how many to deal, if not `start`; with `start` 0 a run goes on from today, on today's climate and peat, for which the last century of `bogs` is enough.
        `evaporation`, `peat_evaporation`: as `aged` and MapGround have them, for squares and cells alike. `gust_rise`, `gust_shelter`, `gust_shake_wind`: as in MapGround, for the cells' storms."""
        raw = raw or Raw.default(download=False)
        bare = MapGround(squares, bounds, evaporation=evaporation)
        grown = Grown.read(Path(inputs), Path(bogs), *bare.squares, start, bare=True)
        grown = grown.in_parts() if grown.way is None else grown
        grown = grown if peat else replace(grown, bog=grown.bog * 0)
        weather = Dealt(raw, *bare.squares, bare.fields["dtr"], aged(squares, bounds, bare.at, start, raw, evaporation=evaporation, peat_evaporation=peat_evaporation and (grown.evaporation or "warmth")), years or start, seed)
        f, res = fetch(bounds, "open", store).fields, load_manifest(store, "open")["res"]
        shore = shore_of(raw, f["land_fraction"], f["elevation"], bounds, res, FORESHORE)
        dry = [not c["treeless"] for c in load_manifest(store, "open")["classes"]]
        at = np.nonzero((np.nan_to_num(f["site_fraction[class]"])[..., dry].sum(-1) > 0) & np.isfinite(f["pr"]).all(-1))
        return cls(MapGround(squares, bounds, block=block, weather=weather, water_steps=steps, grown=grown, rivers=lines, peat_evaporation=peat_evaporation), store, bounds, climate=aged(store, bounds, at, start, raw, evaporation=evaporation), coast=shore, storms=seed, gust_rise=gust_rise, gust_shelter=gust_shelter, gust_shake_wind=gust_shake_wind)

    def _above(self, elevation: np.ndarray, land: np.ndarray, res: float) -> np.ndarray:
        """How far (m) each land cell stands over the height that the climate of 1 km is for: the mean of its square, evened between squares."""
        n = round(CELL_M / res)
        ny, nx = (-(-v // n) for v in land.shape)
        z = np.full((ny * n, nx * n), np.nan)
        z[: land.shape[0], : land.shape[1]] = np.where(land, elevation, np.nan)
        mean = block_mean(z, n)
        mean = mean[tuple(distance_transform_edt(~np.isfinite(mean), return_distances=False, return_indices=True))]
        smooth = map_coordinates(mean, [(v + 0.5) / n - 0.5 for v in self.at], order=1, mode="nearest")
        return np.nan_to_num(elevation[self.at]) - smooth

    def _squares_of(self, bounds: Sequence[float], res: float) -> tuple[np.ndarray, int]:
        """The land square each land cell lies in, or the nearest one, and how many cells had to take another's."""
        s = self.under_squares
        r, c = ((bounds[3] - (self.at[0] + 0.5) * res), (bounds[0] + (self.at[1] + 0.5) * res))
        here = np.stack([s._how["bounds"][3] - r, c - s._how["bounds"][0]], 1) / CELL_M
        number = np.full(s.grid.shape, -1)
        number[s.at] = np.arange(len(s.at[0]))
        i, j = here.astype(int).T
        if (here < 0).any() or (i >= number.shape[0]).any() or (j >= number.shape[1]).any():
            raise ValueError("the squares do not hold the whole window")
        out = number[i, j]
        lost = np.flatnonzero(out < 0)
        for a in range(0, len(lost), 1000):
            k = lost[a : a + 1000]
            out[k] = np.hypot(here[k, 0, None] - s.at[0] - 0.5, here[k, 1, None] - s.at[1] - 0.5).argmin(1)
        return out, len(lost)

    def _kinds(self, there: np.ndarray, wetness: np.ndarray) -> np.ndarray:
        """For each cell and kind of ground, which of its square's kinds gives it water."""
        K = len(wetness)
        far = np.abs(wetness[:, None] - wetness[None]) + np.where(self.dry[:, None] == self.dry[None], 0, 10) + np.where(np.eye(K, dtype=bool), 0, 1e-6)
        return np.where(there[:, None, :], far[None], np.inf).argmin(-1)[self.of]

    def settings(self) -> dict:
        """What this ground runs by, as plain values, with those of its squares."""
        return self._given

    @property
    def corner(self) -> tuple[float, float, float]:
        """West and north edge of the window and the width of a cell, m on the National Grid."""
        return self._given["bounds"][0], self._given["bounds"][3], self.grid.cell_m

    @property
    def yearly(self) -> bool:
        """Whether each year waits for the crowns of the year before."""
        return self.block == 1

    def _lay(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros((*self.grid.shape, *v.shape[1:]), "f4")
        out[self.at] = v
        return out

    def static(self) -> dict[str, np.ndarray]:
        s = self.under_squares.static()
        by_land = self.area * self.dry / np.maximum((self.area * self.dry).sum(-1, keepdims=True), 1e-9)
        deep, base = ((self.own[k] * by_land).sum(-1) for k in ("soil_depth", "base_status"))
        awc = s["awc"][self.under_squares.at] / np.maximum(s["soil_depth"][self.under_squares.at], 1e-9)
        return {"elevation": self.high, "soil_depth": self._lay(deep), "base_status": self._lay(base), "awc": self._lay(np.where(deep > 0, awc[self.of] * deep, 0))}

    def _by_kind(self, v: np.ndarray) -> np.ndarray:
        """The squares' values by kind of ground, (squares, kinds, ...), on the cells; the last kind of a parted ground is bog, its own."""
        kind = np.c_[self.kind, np.full(len(self.of), v.shape[1] - 1)] if v.shape[1] > self.kind.shape[1] else self.kind
        return v[self.of[:, None], kind]

    def _turn(self, year: int) -> None:
        """The slow fields of the century of `year`, as the squares have it now."""
        s = self.under_squares
        age = None if s.grown is None else s.grown.century(year)
        if self.slow and age == self.slow_of:
            return
        self.slow_of = age
        theirs = s.ground(year)
        lay = {k: self._by_kind(theirs[k][s.at]) for k in theirs if k not in ("gleyed", "creg_soil", "site_fraction", "soil_maturity", "canopy_loss", "rsds", "rsds_month")}
        share = self.area
        if s.parted:
            k = np.flatnonzero(s.grown.age >= age)
            wet = s.bog_parts[k[-1]] if len(k) else np.zeros((len(s.at[0]), self.parts.shape[1]), bool)
            since, start = self._since(age), max(s.grown.start, int(s.grown.age[0]))
            came = lambda ever: np.where(ever.any(0), start - s.grown.age[ever.argmax(0)], np.inf)  # noqa: E731  years from bare ground to a bog
            if self.cell_bog is None:
                on = wet[self.of]
                if np.isfinite(since).any():
                    on = on & (since[:, None] >= came(s.bog_parts)[self.of])
                bog = (self.parts * on).sum(1)
            else:
                on = self.cell_bog[k[-1]] if len(k) else np.zeros(len(self.of), bool)
                bog = self.free * (on & (since >= came(self.cell_bog)))
                lay["soil_depth"][:, -1] = np.where(on, np.maximum(self.cell_peat[k[-1]] if len(k) else 0, s.slope_soil[self.of]), lay["soil_depth"][:, -1])
            left = np.where(s.under_bog, 1 - (bog / np.maximum(self.free, 1e-30))[:, None], 1.0)
            share = np.c_[self.area * left, bog]
        # Soil follows the actual class, even where its water comes from another kind.
        mire = np.zeros_like(share, bool)
        if s.parted:
            mire[:, -1] = s.bog_soil
        elif s.mapped_bog is not None:
            mire = s.mapped_bog[self.of]
        self.areas = share
        own = np.arange(self.area.shape[1])
        if s.grown is None:
            lay |= self.own
        else:  # a cell's own soil, but where peat has changed it
            soil, rock = s.bare[0][self.of[:, None], self.kind], s.rock_base[self.of[:, None], self.kind]
            for k, was in (("soil_depth", soil), ("base_status", rock)):
                lay[k][:, own] = np.where(np.isclose(lay[k][:, own], was, rtol=1e-5), self.own[k], lay[k][:, own])
        fraction = self.water.copy()
        fraction[self.at] = share
        if self.coast is not None and age is not None:
            fraction = np.where(self.coast.sea(age)[..., None], self.water, fraction)
        self.slow = {k: self._lay(v) for k, v in lay.items()} | {"site_fraction": fraction, "soil_maturity": self._old(age), "canopy_loss": np.zeros(self.grid.shape, "f4")}
        self.slow |= anchorage(self, mire, "creg_soil" in theirs)
        if self.fifty is not None:
            self.slow["gust_50"] = self._lay(self.fifty)
        if self.sun is not None:
            self.slow |= {"rsds": self._lay(self.sun @ MONTHS / MONTHS.sum()), "rsds_month": self._lay(self.sun)}

    def _since(self, age: int | None) -> np.ndarray:
        """Years since the sea left each cell, endless where it never lay."""
        return np.full(len(self.of), np.inf) if self.dried is None or age is None else np.where(np.isfinite(self.dried[age]), self.dried[age] - age, np.inf)

    def _old(self, age: int | None) -> np.ndarray:
        out = np.full(self.grid.shape, MATURE, "f4")
        out[self.at] = np.minimum(self._since(age), MATURE)
        return out

    def _weather(self, year: int) -> dict[str, np.ndarray]:
        s = self.under_squares
        span = 100 * s.held
        year = year // span * span + year % 100 % s.worked if s.worked < 100 or s.held > 1 else year  # the year whose water stands for this one
        now = self.fields if self.climate is None else self.climate(year)
        if self.climate is not None:
            now = now | {"tas": now["tas"] + self.above[:, None] * LAPSE}
        if s.weather is None:
            return now
        theirs, mean = s.weather(year, *s.squares), s.weather.base(year)
        return {"tas": now["tas"] + (theirs["tas"] - mean["tas"])[self.of]} | {k: now[k] * (theirs[k] / np.maximum(mean[k], 1e-6))[self.of] for k in ("pr", "pet")}

    def _year(self, year: int, theirs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        self._turn(year)
        s, w = self.under_squares, self._weather(year)
        t = w["tas"]
        cells = {"t_cold": t.min(-1), "t_warm": t.max(-1), "gdd5": (np.maximum(t - 5, 0) * DAYS).sum(-1), "gdd55": (np.maximum(t - 5.5, 0) * DAYS).sum(-1), **w}
        cells |= {k: self._by_kind(v[s.at]) for k, v in theirs.items()}
        cells["moisture"] = (np.nan_to_num(cells["aet_pet_tm"]) * self.areas).sum(-1)
        if self.fifty is not None:
            cells["gust"] = storm.gust(self.fifty, storm.rarity(self.storms, year + 1)[year])
        return {k: self._lay(v) for k, v in cells.items()}

    def forcing(self, years: range, part: tuple = (...,), slow: bool = True) -> dict[str, np.ndarray]:
        """Fields of each year, years first, as MapGround gives them."""
        self._hand_over()
        theirs = self.under_squares.forcing(years, slow=False)
        by_sq = BY_SQUARE + tuple(k for k in ("snow_days", "snow_bare") if k in theirs)
        rows = []
        for i, y in enumerate(years):
            now = self._year(y, {k: theirs[k][i] for k in by_sq})
            if "water_depth_years" in theirs:
                now["water_depth_years"] = self._lay(np.ones(len(self.at[0])))
            rows.append({k: v[part] for k, v in (now | (self.slow if slow else {})).items()})
        return {k: np.stack([f[k] for f in rows]) for k in rows[0]}

    def ground(self, year: int, part: tuple = (...,)) -> dict[str, np.ndarray]:
        """The fields that hold for the whole century of `year`, one of the years at hand, without years."""
        self._turn(year)
        return {k: v[part] for k, v in self.slow.items()}

    def accept(self, year: int, fields: dict[str, np.ndarray], part: tuple = (...,)) -> None:
        """What the trees hand back at the end of a year: crown cover, (rows, columns, classes), of the whole window or of a `part`; the parts must cover its land."""
        if year not in self.crowns:
            self.crowns[year] = np.full((*self.grid.shape, len(self.classes)), np.nan, "f4")
        self.crowns[year][part] = fields["crown_cover"]

    def save(self, path: str | Path, year: int) -> None:
        """As `MapGround.save`: what the squares' water and the crowns over the cells need to go on at `year`."""
        plain, arrays = self.under_squares._remembered(year)
        at = self.climate and mark(self.climate(year - 1))
        write_memory(path, self.settings(), year, {"squares": plain, "slow_of": self.slow_of, "climate": at}, arrays | {f"cells.{y}": v for y, v in self.crowns.items()})

    def load(self, path: str | Path) -> int:
        """As `MapGround.load`."""
        said, arrays = read_memory(path, self.settings())
        year = said["year"]
        if (self.climate and mark(self.climate(year - 1))) != said["climate"]:
            raise ValueError(f"the climate of year {year - 1} is not what the saved run had")
        cells = {int(k.split(".")[1]): arrays.pop(k) for k in [*arrays] if k.startswith("cells.")}
        self.under_squares._recall(said["squares"] | {"year": year}, arrays)
        self.slow, self.slow_of, self.crowns = {}, said["slow_of"], cells
        return year

    def _hand_over(self) -> None:
        """Give the squares the crowns over each kind of their ground, the mean by area of cells the sea does not hold; ground of a square that no cell has takes the mean of the square."""
        s = self.under_squares
        n, K = len(s.at[0]), self.area.shape[1]
        where = self.of[:, None] * K + self.kind
        dry = np.ones(len(self.of), bool) if self.coast is None or self.slow_of is None else ~self.coast.sea(self.slow_of)[self.at]
        area = self.area * dry[:, None]
        for year, crowns in sorted(self.crowns.items()):
            v = crowns[self.at][:, :K].astype(float)
            if np.isnan(v).any():
                raise ValueError(f"crowns were handed back for {np.isfinite(v).all(-1).sum()} of {len(v)} land cells")
            total, over = (np.bincount(where.ravel(), x.ravel(), n * K).reshape(n, K) for x in (v * area, area))
            by_square = total.sum(1) / np.maximum(over.sum(1), 1e-30)
            mean = np.where(over > 0, total / np.where(over > 0, over, 1), by_square[:, None])
            s.accept(year, {"crown_cover": s._lay(mean if not s.parted else np.c_[mean, by_square])})
        self.crowns = {}
