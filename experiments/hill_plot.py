"""uv run --with matplotlib python experiments/hill_plot.py hill.npz"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from hill_memory import NAMES

data = np.load(sys.argv[1])
err = abs(data["errors"]) * 100
times = data["times"]
print("Median and maximum absolute errors (%)")
for mode in range(2):
    for i, name in enumerate(NAMES):
        a = err[:, i, mode]
        print(
            name,
            np.round(np.median(a, axis=(0, 1)), 3),
            np.round(a.max(axis=(0, 1)), 3),
            (a[..., 1:3].max(axis=-1) < 10).sum(),
        )
paired = (err[:, 2, 0] - err[:, 0, 0]).reshape(81, 3, 6, 4)
print("Median paired change by seed", np.median(paired, axis=(0, 2)))
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharey=True)
for row, (metric, title) in enumerate(
    [(0, "First day after pulse"), (3, "One decay time later")]
):
    for col, x in enumerate(([1, 1, 2, 8, 32, 64, 128], times[:-1])):
        ax = axes[row, col]
        ax.axhline(10, ls=":", color="gray")
        for mode, label, color in [
            (0, "From start", "#006489"),
            (1, "Fresh each day", "#c65023"),
        ]:
            y = np.median(err[:, :, mode, :, metric], axis=(0, 2))
            ax.semilogy(x[2:], y[2:], "o-", color=color, label=label)
            ax.scatter(
                x[0], y[0], edgecolors=color, marker="s", s=80, facecolors="none"
            )
            ax.scatter(x[1], y[1], color=color, marker="x", s=65)
        ax.set_title(title)
        if not col:
            ax.set_xscale("log", base=2)
            ax.set_xticks(x[1:], labels=x[1:])
        ax.set_xlabel("Stored numbers" if not col else "µs per step of 18 forecasts")
        if not col:
            ax.set_ylabel("Median absolute error (%)")
        ax.grid(alpha=0.15)
axes[0, 0].legend()
fig.suptitle(
    "Hill drainage   /   square = total, cross = slow mode, circles = connected cells"
)
fig.savefig("experiments/hill_memory.png", dpi=150)
