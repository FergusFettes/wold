"""Does a gradual fall in leakage work across the three parts of held soil?"""

import numpy as np
from first_peat import PET, RAIN, grow, panel
from peat_leak import ARMS, leak

from wold.engine.held import PERCH_LEAKS

RULES = ("unchanged", "5 cm", "trace")


def compare(seed):
    rates = np.repeat(PERCH_LEAKS, len(RULES))
    rules = [ARMS.index(name) for name in RULES]

    def change(sink, depth, arm):
        return leak(sink, depth, np.take(rules, arm % len(RULES)))

    h = panel(seed, PET[1], len(rates), change, rates)
    h = h.reshape(len(h), len(PERCH_LEAKS), len(RULES), *h.shape[2:])
    # Compare unchanged and immediate closure at every century with first_peat.
    np.testing.assert_array_equal(h[:, 0, [0, 2]], grow(seed)[:, [0, 3]])
    return h


if __name__ == "__main__":
    print(RAIN, RULES, flush=True)
    for seed in range(3):
        history = compare(seed)
        for rate, h in zip(PERCH_LEAKS, history.swapaxes(0, 1), strict=True):
            deep = (h[-1] >= 0.4).sum((2, 3))
            print(seed, rate, "ever positive", (h[:, 0] > 0).any(0).sum((1, 2)).tolist(),
                  "deep", deep[0].tolist(), "change", (deep[1:] - deep[0]).tolist(), flush=True)
