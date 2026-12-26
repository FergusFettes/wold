"""A whole living model on wold's ground: grass that thins in dry years and on wet ground, and gives its cover back to the water. Its numbers are made up, to show the exchange and nothing about grass.

uv run python scripts/toy_grass.py STORE RIVERS.npz WEST SOUTH EAST NORTH     (a store of 1 km on the National Grid; docs/public.md)"""

import sys

import numpy as np

import wold


def live(ground: wold.LivingGround, years: int) -> np.ndarray:
    """Cover, (years, rows, columns, classes)."""
    room = np.array([not c.treeless for c in ground.classes])
    cover, kept = np.where(ground.grid.land_mask()[..., None] & room, 0.5, 0.0), []
    for start in range(0, years, ground.block):
        block = range(start, min(start + ground.block, years))
        fields = ground.forcing(block)
        for i, year in enumerate(block):
            warm = np.clip(fields["gdd5"][i] / 1000, 0, 1)[..., None]
            wanted = room * warm * fields["aet_pet_tm"][i] * (fields["water_depth"][i].min(-1) > 0.1)  # short of heat, short of water, or drowned
            cover = cover + 0.3 * (wanted - cover)
            ground.accept(year, {"crown_cover": cover.astype("f4")})
            kept.append(cover)
    return np.stack(kept)


if __name__ == "__main__":
    store, rivers, *box = sys.argv[1:]
    out = live(wold.MapGround(store, [float(v) for v in box], block=5, rivers=rivers), 20)
    print("mean cover by year:", out.mean((1, 2, 3)).round(3))
