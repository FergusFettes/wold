"""The tile store: one cloud-optimised GeoTIFF per block and group, and a manifest. See
docs/tile-format.md."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.windows import Window

from .grid import Grid
from .sources import AGENT, sha256
from .sources.rasters import GDAL_HTTP

FORMAT = "wold-tiles/2"


def is_remote(root) -> bool:
    return str(root).startswith(("http://", "https://"))


@contextmanager
def replacing(root: Path):
    """A directory to build a store in. It takes the place of `root` only if the block finishes."""
    root.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{root.name}-new-", dir=root.parent))
    tmp.chmod(0o755)
    try:
        yield tmp
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    old = tmp.with_name(tmp.name.replace("-new-", "-old-"))
    if root.exists():
        root.rename(old)
    tmp.rename(root)
    shutil.rmtree(old, ignore_errors=True)


def write_block(root: Path, group: str, row: int, col: int, grid: Grid, bands: list[tuple[str, np.ndarray]]) -> dict:
    rel = f"{group}/{row:04d}_{col:04d}.tif"
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    ny, nx = grid.shape
    with rasterio.open(p, "w", driver="COG", dtype="float32", count=len(bands), width=nx, height=ny, crs=grid.crs,
                       transform=grid.transform, nodata=np.nan, compress="DEFLATE", predictor="FLOATING_POINT",
                       blocksize=128, overviews="NONE", interleave="BAND") as dst:
        for i, (name, a) in enumerate(bands, 1):
            dst.write(a.astype("float32"), i)
            dst.set_band_description(i, name)
    return {"group": group, "path": rel, "row": row, "col": col, "bounds": list(grid.bounds),
            "bytes": p.stat().st_size, "sha256": sha256(p)}


@dataclass
class Tile:
    """Fields over a box: (ny, nx), (ny, nx, 12) for months, (ny, nx, classes) for `name[class]`."""

    grid: Grid
    fields: dict[str, np.ndarray]
    classes: list[dict]
    manifest: dict
    blocks_read: list[str] = field(default_factory=list)


def load_manifest(root: str | Path, profile: str) -> dict:
    """What a store says of itself: its box, cell size, classes, fields with units and sources, files with checksums, licence."""
    if is_remote(root):
        r = requests.get(f"{str(root).rstrip('/')}/{profile}/manifest.json", headers=AGENT, timeout=60)
        r.raise_for_status()
        m = r.json()
    else:
        m = json.loads((Path(root) / profile / "manifest.json").read_text())
    if m["format"] != FORMAT:
        raise ValueError(f"store format {m['format']!r}, this wold reads {FORMAT!r}")
    if m["profile"] != profile:
        raise ValueError(f"store was built under {m['profile']!r}, not {profile!r}")
    return m


def fetch(bbox: Sequence[float], profile: str = "open", root: str | Path = "out", groups: tuple[str, ...] | None = None, verify: bool = False) -> Tile:
    """Read a box (xmin, ymin, xmax, ymax in the store's CRS, on cell edges), opening only the
    blocks it touches. `root` is a directory or an http(s) URL."""
    m = load_manifest(root, profile)
    grid = Grid(m["crs"], m["res"], *map(float, bbox))
    x0, y0, x1, y1 = m["bounds"]
    if grid.xmin < x0 or grid.ymin < y0 or grid.xmax > x1 or grid.ymax > y1:
        raise ValueError(f"box {grid.bounds} is outside the store's {m['bounds']}")
    if unknown := set(groups or ()) - set(m["groups"]):
        raise ValueError(f"no group {sorted(unknown)}; the store has {sorted(m['groups'])}")
    base = f"/vsicurl/{str(root).rstrip('/')}/{profile}" if is_remote(root) else str(Path(root) / profile)
    data, read = {}, []
    for g, bands in m["groups"].items():
        if groups and g not in groups:
            continue
        out = np.full((len(bands), *grid.shape), np.nan, "float32")
        for b in m["blocks"]:
            bx0, by0, bx1, by1 = b["bounds"]
            ix0, iy0, ix1, iy1 = max(bx0, grid.xmin), max(by0, grid.ymin), min(bx1, grid.xmax), min(by1, grid.ymax)
            if b["group"] != g or ix0 >= ix1 or iy0 >= iy1:
                continue
            if verify and not is_remote(root) and sha256(Path(base) / b["path"]) != b["sha256"]:
                raise ValueError(f"{b['path']} does not match its checksum")

            def px(v):
                return round(v / grid.res)

            w = Window(px(ix0 - bx0), px(by1 - iy1), px(ix1 - ix0), px(iy1 - iy0))
            r, c = px(grid.ymax - iy1), px(ix0 - grid.xmin)
            with rasterio.Env(**(GDAL_HTTP if is_remote(root) else {})), rasterio.open(f"{base}/{b['path']}") as src:
                out[:, r:r + w.height, c:c + w.width] = src.read(window=w)
            read.append(b["path"])
        stacks: dict[str, list] = {}
        for i, band in enumerate(bands):
            stacks.setdefault(band["field"], []).append((band["index"], out[i]))
        for name, layers in stacks.items():
            data[name] = layers[0][1] if layers[0][0] is None else np.stack([a for _, a in layers], -1)
    return Tile(grid, data, m["classes"], m, read)
