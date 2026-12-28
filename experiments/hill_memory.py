"""Synthetic hill forecasts. Run with OPENBLAS_NUM_THREADS=1."""

import os
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from wold.physics import Hillslope

SEEDS = (52, 53, 54)
NAMES = ("total", "slow", "2", "8", "32", "64", "128")


def inputs():
    # Unit volume per month, then another unit on the first dry morning.
    rain = np.zeros((40, 18))
    for i, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        group = rain[:, 6 * i : 6 * i + 6]
        group[:30, :2] = 1 / 30
        group[rng.choice(30, 6, replace=False), 2:4] = 1 / 6
        start = rng.integers(25)
        group[start : start + 6, 4:] = 1 / 6
    return rain


def basis(hill, order, n):
    edges = np.linspace(0, hill.length_m, n + 1)
    k = hill.conductivity * np.repeat(order, n // 2)
    rates, modes, outlet = hill.spectrum(edges, cell_k=k)
    # Equal capacities. State is the projection of cell volumes.
    flux = modes[0] * outlet / (hill.yield_fraction * hill.length_m / n)
    return rates, modes, flux


def advance(state, rates, flux, days=1):
    fraction = -np.expm1(-days * rates)
    return (1 - fraction[:, None]) * state, (flux * fraction / rates) @ state


def run(hill, order, n):
    rates, modes, flux = basis(hill, order, n)
    edges = np.linspace(0, hill.length_m, n + 1)
    width = hill.length_m / 8
    pulse = np.array(
        [hill.pulse(edges, x, width, 1) for x in (width, hill.length_m - width)]
    ).T
    pulse *= hill.yield_fraction * hill.length_m / n
    rain = inputs()
    x = np.zeros((n, rain.shape[1]))
    uniform = modes.mean(axis=0)
    total = modes.sum(axis=0)
    history, q = [], []
    balance = 0
    for day, wet in enumerate(rain):
        x += uniform[:, None] * wet
        if day == 30:
            x += modes.T @ np.tile(pulse, 9)
        history.append(x)
        x, flow = advance(x, rates, flux)
        q.append(flow)
        balance = max(
            balance,
            abs(
                total @ x
                + np.sum(q, axis=0)
                - rain[: day + 1].sum(axis=0)
                - (day >= 30)
            ).max(),
        )
    assert balance < 1e-7
    # Late daily volume one e-folding time after the last pulse.
    wait = 1 / rates[0]
    history.append(advance(history[30], rates, flux, wait)[0])
    q.append(advance(history[-1], rates, flux)[1])
    truth = np.array(q)
    if n != 512:
        return truth, balance

    forecasts = []
    for name in NAMES:
        if name == "total":
            r, f, project = rates[:1], rates[:1], total[None, :]
        elif name == "slow":
            r, f, project = rates[:1], flux[:1], np.eye(1, n)
        else:
            count = int(name)
            r, v, f = basis(hill, order, count)
            project = v.T @ modes.reshape(count, -1, n).sum(axis=1)
        # Project each morning separately, or only the incoming volumes.
        fresh, free = [], []
        y = np.zeros((len(r), rain.shape[1]))
        load = project @ uniform
        shock = project @ (modes.T @ np.tile(pulse, 9))
        for day, wet in enumerate(rain):
            y += load[:, None] * wet
            if day == 30:
                y += shock
                late = advance(y, r, f, wait)[0]
            y, flow = advance(y, r, f)
            free.append(flow)
        free.append(advance(late, r, f)[1])
        fresh = [advance(project @ h, r, f)[1] for h in history]
        forecasts.append([free, fresh])
    return truth, balance, np.array(forecasts)


def scores(q):
    return np.stack(
        [
            q[..., 30, :],
            q[..., :40, :].max(axis=-2),
            q[..., 30:40, :].sum(axis=-2),
            q[..., 40, :],
        ],
        axis=-1,
    )


def timing():
    # Median microseconds per daily step of 18 parallel forecasts, fixed coefficients.
    times = []
    for n in (1, 1, 2, 8, 32, 64, 128, 512):
        x = np.zeros((n, 18))
        r = np.exp(-np.arange(1, n + 1) / 100)[:, None]
        w = np.ones(n) / n
        load = np.ones_like(x) / n
        samples = []
        for _ in range(7):
            start = perf_counter()
            for _ in range(2000):
                x += load
                w @ x
                x *= r
            samples.append((perf_counter() - start) * 500)
        times.append(np.median(samples))
    return times


def main():
    rows = []
    worst = 0
    for length, k, depth, order in product(
        (20, 40, 80), (2, 5, 10), (1, 2, 3), ((1, 1), (1, 0.1), (0.1, 1))
    ):
        hill = Hillslope(length, k, depth, 0.1)
        ref, balance, pred = run(hill, order, 512)
        worst = max(worst, balance)
        base = scores(ref)
        assert np.all(base > 0)
        grids = [scores(run(hill, order, n)[0]) for n in (128, 256)]
        rows.append((scores(pred) / base - 1, np.array(grids) / base - 1, base))
    errors, grid, base = map(np.array, zip(*rows))
    assert np.isfinite(errors).all()
    times = timing()
    print("balance", worst, "grid", abs(grid).max(axis=(0, 2)), "us", times)
    out = Path(os.getenv("SWARM_JOB_SUMMARY", "."))
    np.savez(out / "hill.npz", errors=errors, grid=grid, base=base, times=times)


if __name__ == "__main__":
    main()
