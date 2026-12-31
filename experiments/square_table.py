"""One table that lets go by the square of what it holds: slow when low, quick when full (experiments/square_table.yaml). Paper: no river's flow, no well.

uv run --with pandas python experiments/square_table.py SPLIT.csv     # what leaves the soil by fields_abroad.py, through each table
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fields_abroad as fa
import rivers_abroad_score as sc

DAYS, PARTS = 365 / 12, 10
M = 45.0  # Brutsaert 2008, days, the pace of low flows
SAID_AT = {"the mean flow": 1.0, "low flow, half the mean": 0.5, "high flow, twice the mean": 2.0}


def step(s, inflow, k, dt):
    """What is held after `dt` days of `inflow` mm a day, for ds/dt = inflow - s^2 / k. Exact."""
    even = np.sqrt(np.maximum(inflow, 0) * k)
    dry = s / (1 + s * dt / k)
    t = np.tanh(even * dt / k)
    return np.where(even > 1e-9, even * (s + even * t) / np.maximum(even + s * t, 1e-12), dry)


def square(off, at: float, days: float = M):
    """Outflow by month, mm, and the mean held in each month, for a table whose flow falls away at a pace of `days` when it flows `at` times the mean of `off`. The first years are run twice.
    Flow q = s^2 / k falls away with a time q / -q' = s / 2q = sqrt(k / q) / 2, so k = (2 days)^2 q."""
    mean = off.mean((1, 2)) / DAYS
    k = (2 * days) ** 2 * at * mean
    s, dt = np.sqrt(k * mean), DAYS / PARTS
    out, held = np.empty(off.shape), np.empty(off.shape)
    for y in [*range(min(5, off.shape[1])), *range(off.shape[1])]:
        for m in range(12):
            was, q, stood = s, off[:, y, m] / DAYS, 0.0
            for _ in range(PARTS):
                now = step(s, q, k, dt)
                stood, s = stood + (s + now) / 2 / PARTS, now
            out[:, y, m], held[:, y, m] = off[:, y, m] - (s - was), stood
    return out, held


def even_pace(off, days: float):
    """The same for a table that empties at one pace at any height, as wold's."""
    s, keep = off.mean((1, 2)) / DAYS * days, np.exp(-DAYS / days)
    out, held = np.empty(off.shape), np.empty(off.shape)
    for y in [*range(min(5, off.shape[1])), *range(off.shape[1])]:
        for m in range(12):
            q = off[:, y, m] / DAYS * days
            now = q + (s - q) * keep
            out[:, y, m], held[:, y, m] = off[:, y, m] - (now - s), q + (s - q) * (1 - keep) * days / DAYS
            s = now
    return out, held


def split(off):
    """The river map's plain rule: 42 % waits 122 days, the rest leaves in its month."""
    out, held = even_pace(off * sc.SHARE, sc.SLOW)
    return out + (1 - sc.SHARE) * off, held


def turn(held) -> np.ndarray:
    """When the level is highest, months from the start of January, by the yearly wave of its mean year."""
    v = held.mean(1)
    return (-np.angle((v * np.exp(-2j * np.pi * (np.arange(12) + 0.5) / 12)).sum(-1)) * 12 / (2 * np.pi)) % 12


def tables() -> dict:
    out = {"45 days throughout": lambda o: even_pace(o, M), "42 % waits 122 days": split}
    out |= {f"square, 45 days at {k}": lambda o, at=at: square(o, at) for k, at in SAID_AT.items()}
    return out | {"square, 90 days at the mean flow": lambda o: square(o, 1.0, 90.0), "64 days throughout": lambda o: even_pace(o, M * 2**0.5), "32 days throughout": lambda o: even_pace(o, M / 2**0.5), "90 days throughout": lambda o: even_pace(o, 90.0)}


def paper(split_file: str) -> None:
    b, on, _, _, soils = fa.scored(split_file)
    danish = (b.set == "CAMELS-DK").to_numpy()
    for title, at in {"Germany": ~danish, "Denmark": danish}.items():
        first = 0 if title == "Germany" else 38
        off = soils[fa.JUDGED][at][:, first : first + (70 if title == "Germany" else 31)]
        mm = even_pace(off, M)[1]
        base, when = np.ptp(mm.mean(1), axis=1), turn(mm)
        print(f"{title}, {at.sum()} rivers: April and May | July and August | September to November | level highest, days after 45 days throughout | its swing over that | snow {np.median(b.snow[at]):.2f} of rain")
        say = lambda v: " ".join(f"{np.median(v[:, m].mean(1)):.2f}" for m in (slice(3, 5), slice(6, 8), slice(8, 11)))  # noqa: E731
        print(f"  {'leaves the soil':44s}", say(off.mean(1) / off.mean((1, 2))[:, None]))
        for name, rule in tables().items():
            q, held = rule(off)
            print(f"  {name:44s}", say(q.mean(1) / q.mean((1, 2))[:, None]), f"| {np.median((turn(held) - when + 6) % 12 - 6) * DAYS:+.0f} | {np.median(np.ptp(held.mean(1), axis=1) / base):.2f}")


if __name__ == "__main__":
    paper(sys.argv[1])
