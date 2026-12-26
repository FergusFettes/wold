"""How long a slope can hill soil drain through itself, at the speeds measured in it? (hill_reach.yaml). Reads wold's published data, 40 MB or so.

uv run python experiments/hill_reach.py"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from hill_soil import SPEEDS

from wold import hub
from wold.store import fetch

BOXES = {"north Pennines": (360_000, 520_000, 390_000, 550_000), "Plynlimon": (270_000, 270_000, 300_000, 300_000), "Cairngorms": (290_000, 780_000, 320_000, 810_000),
         "Dartmoor": (250_000, 60_000, 280_000, 90_000), "Galloway": (230_000, 570_000, 260_000, 600_000)}
SOIL_M, HIGH_M, WHOLE_M = 1.0, 200, 264  # WHOLE_M: twice the middle way to a mapped stream on northern building squares, 132 m (north_bogs.yaml)
SPEED = {k: float(v(np.array(SOIL_M))) for k, v in SPEEDS.items() if v} | {"Maesnant, whole soil": 0.81}  # m a day, mean over the soil; the last second hand in Holden & Burt 2002


def main() -> None:
    store = hub.data().store
    with ThreadPoolExecutor(5) as pool:
        got = list(pool.map(lambda b: fetch(b, "open", store).fields, BOXES.values()))
    for name, f in zip(BOXES, got, strict=True):
        f = {k: np.asarray(f[k], float) for k in ("slope", "pr", "pet", "elevation", "land_fraction")}
        on = (f["elevation"] > HIGH_M) & (f["land_fraction"] > 0.9) & np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1)
        fall, spare = np.sin(np.radians(f["slope"][on])), (f["pr"] - f["pet"])[on]
        winter, year = np.maximum(spare[:, [11, 0, 1]].sum(1), 1) / 90 / 1000, np.maximum(spare.sum(1), 1) / 365 / 1000
        print(f"{name}: {on.sum()} squares over {HIGH_M} m, {np.median(f['slope'][on]):.0f} degrees; {1000 * np.median(winter):.1f} mm a day to spare in winter, {1000 * np.median(year):.1f} over the year")
        for k, v in SPEED.items():
            far = v * SOIL_M * fall / winter
            print(f"  {k:24} drains {np.median(far):4.0f} m of slope in winter, tenths {np.quantile(far, 0.1):.0f} and {np.quantile(far, 0.9):.0f}, {np.median(v * SOIL_M * fall / year):4.0f} at the year's mean;"
                  f" {WHOLE_M} m in winter on {np.mean(far > WHOLE_M):.0%} of squares, on {np.mean(10 * far > WHOLE_M):.0%} if ten times as fast")


if __name__ == "__main__":
    main()
