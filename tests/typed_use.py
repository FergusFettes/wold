"""wold as another package uses it, for the type checker; never run."""

from pathlib import Path

import numpy as np

import wold


def tiles(out: Path) -> np.ndarray:
    grid = wold.Grid("EPSG:27700", 1000, 0, 0, 10_000, 10_000)
    manifest: dict = wold.cut(grid, "open", out, wold.Raw.default(download=False), habitat_preset="mosaic", water="natural")
    tile: wold.Tile = wold.fetch(manifest["bounds"], "open", out, groups=("static",))
    return tile.fields["elevation"]


def water(store: Path, lines: Path) -> np.ndarray:
    raw = wold.Raw.default()
    places, fields = wold.read_cells(store, (0, 0, 20_000, 20_000), np.arange(3), np.arange(3))
    record = wold.Record.of([wold.terraclimate(raw, -1.5, 52.0)])
    stream = wold.limits(places, (0, 0, 20_000, 20_000), 1000, np.arange(3), np.arange(3), record, lines, store, raw)
    engine = wold.Engine(places, ["simple"], ["limited"], ["on"], bog=False)
    year = engine.year({k: fields[k][None] for k in ("tas", "pr", "pet")} | {"flow": stream.flow[0][stream.index][None]})
    return year["water_depth"]


def forest(store: Path, lines: Path, inputs: Path, run: Path) -> dict[str, np.ndarray]:
    raw, box = wold.Raw.default(), (0, 0, 20_000, 20_000)
    at = wold.MapGround(store, box).at
    grown = wold.Grown.read(inputs, run, at[0], at[1], 7000)
    weather = wold.Dealt(raw, at[0], at[1], 7.0, wold.aged(store, box, at, 7000, raw), 10, seed=1)
    ground = wold.MapGround(store, box, weather=weather, grown=grown, rivers=lines, storms=1)
    return ground.forcing(range(1))


def blown(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    _ = wold.storm.fifty_year_gust(x, y, 0.0, coast_km=10.0)
    return wold.storm.gust(wold.storm.fifty_year_gust(x, y, 0.0), wold.storm.rarity(1, 10)[3])


def lines(path: Path) -> np.ndarray:
    n = wold.rivers.Network.load(path)
    return n.width() + n.depth(at="riffle")


def one_call(store: str, out: Path) -> None:
    water = wold.datasets.average_water(store)
    wold.datasets.to_geotiff(water["water_depth"], out, water.attrs["crs"])


def anyones(ground: wold.LivingGround) -> dict[str, np.ndarray]:
    return ground.forcing(range(ground.block))


def both(a: wold.MapGround, b: wold.FineGround) -> list[dict[str, np.ndarray]]:
    return [anyones(a), anyones(b)]


def far(cost: np.ndarray, z: np.ndarray) -> np.ndarray:
    return wold.gates.spread(cost, 50.0, 0, z, wold.gates.gait(climb=2.0), np.zeros(0, int))[0]


def warmer(store: Path, weather: wold.Warmed) -> dict[str, np.ndarray]:
    scenario = wold.Warmed(weather.drivers, degrees=2.0, humidity="relative")
    return wold.MapGround(store, (0, 0, 20_000, 20_000), weather=scenario).forcing(range(1))
