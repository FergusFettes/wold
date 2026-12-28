"""Building. uv run python experiments/thin_peat.py > thin.csv"""
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import numpy as np
from wold.engine import Engine, Places
from wold.history import nation, peat


def main():
    rain, length, slope = np.array(list(product([900, 1140, 1350], [150, 300, 600], [0, .05, .1, .2]))).T
    n = len(rain)
    one = np.ones((n, 1))
    p = Places(list(map(str, range(n))), ["lower_slope"], one, one * .5, one * 5, one * 0, np.full(one.shape, "silt_loam"),
               bog=np.zeros(n, bool), slope=slope[:, None], to_channel=length/2)
    summer = -np.cos(np.arange(12) * np.pi / 6)
    climate = dict(tas=one*(8+6*summer), pet=one*(55+45*summer), pr=rain[:, None]*np.ones(12)/12)
    print("seed,height,double,bound,rain,length,slope,peat,minimum,first_below,first_dry_months")
    for seed, height, double, bound in product(range(3), (5, 1), (False, True), (False, True)):
        dry = []

        class Observe(Engine):
            def year(self, *args, **kw):
                f = super().year(*args, **kw)
                if len(dry) < peat.YEARS:
                    dry.append((f["water_depth"][0, :, 0] > peat.LITTER_M).sum(1))
                return f

        with patch.object(peat, "Engine", Observe):
            b, loss = peat.bogs(replace(p, height=one*height), lambda age: climate, given=.12, seed=seed,
                                double_slope=double, bound_peat=bound, washes=peat.WASHED, **nation.month(20))
        assert loss < 1e-7
        for i, series in enumerate(b[:, 0].T):
            below = np.flatnonzero(series < peat.BOG_M)
            print(seed, height, int(double), int(bound), rain[i], length[i], slope[i], series[-1], series.min(),
                  100*(1+below[0]) if len(below) else 0, np.sum(dry, axis=0)[i], sep=",", flush=True)


if __name__ == "__main__":
    main()
