"""The shortage of dry years at two places in Britain by two weathers and two forms of evaporation, taken apart (drought_line_runs.yaml).

uv run --with-editable WEALD python experiments/drought_apart.py GAUGES.npz TERRA.npz   (HadUK-Grid's years as a run swings them; the places of TerraClimate's)"""

import sys

import numpy as np
from drought_judges import index
from drought_line import BASE, STORE, evaporation

from wold.sources import Raw, records
from wold.sources.climate import thornthwaite


def main(gauges, terra):
    g, t, raw = np.load(gauges), np.load(terra), Raw.default()
    for i, place in enumerate(g["place"]):
        lat = float(t["lat"][i])
        c = records.terraclimate(raw, round(float(t["lon"][i]), 3), round(lat, 3))
        on = (c["years"] >= BASE[0]) & (c["years"] <= BASE[1])
        short = {("gauges", "warmth"): 1 - g["aet_pet_tm_as_scored"][i], ("gauges", "runs"): 1 - g["aet_pet_tm"][i]}
        for form in ("warmth", "runs"):
            pet = evaporation(form, thornthwaite(c["tas"], np.full(len(c["tas"]), lat)), c["pet"], on)
            short["TerraClimate", form] = 1 - index(c["pr"][None], pet[None], c["tas"][None], STORE, True)[0][on]
        for (weather, form), s in short.items():
            print(f"{place}, {weather}, evaporation by {form}: mean {s.mean():.2f}, 1976 {s[g['years'] == 1976][0]:.2f}, driest tenth {np.sort(s)[-4:].mean():.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
