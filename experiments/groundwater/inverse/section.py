"""A made-up hillside cut from divide to stream: 100 m long, 5 m deep, unit width.

Head h is the rise over a flat, steady water table at the top of the section, small beside 5 m. Below it all is saturated.
    inside    div(K grad h) = 0          (`stepped` keeps elastic storage, to test leaving it out)
    top       Sy dh/dt = recharge - K dh/dz
    stream    h = 0 at x = 0, top to base
    divide, base  shut
Metres and days. `K` is the flow speed of the open ground, `kz` its upright share.
"""
from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_array, diags_array
from scipy.sparse.linalg import splu

LONG, DEEP = 100.0, 5.0
RAIN, WET_DAYS = 0.010, 1.0


class Tight(NamedTuple):
    """A tight layer: depth to its top, thickness, how many times tighter than the rest, and its gaps as (from, to) m off the stream."""
    top: float
    thick: float
    times: float
    gaps: tuple = ()
    starts: float = 0.0
    dip: float = 0.0  # m deeper per m uphill


def ground(layers, nx, nz):
    """Flow speed over that of the open ground, (nx, nz), z down from the top."""
    x = (np.arange(nx) + .5) * LONG / nx
    z = ((np.arange(nz) + .5) * DEEP / nz)[None, :]
    k = np.ones((nx, nz))
    for y in layers:
        top = (y.top + y.dip * x)[:, None]
        shut = x >= y.starts
        for a, b in y.gaps:
            shut &= ~((x > a) & (x < b))
        k[shut[:, None] & (z > top) & (z < top + y.thick)] = 1 / y.times
    return k


def links(k, kz=1.0):
    """Conductance of each face, for K = 1: along, down, to the stream, to the top."""
    nx, nz = k.shape
    dx, dz = LONG / nx, DEEP / nz
    along = dz / dx * 2 / (1 / k[1:] + 1 / k[:-1])
    down = kz * dx / dz * 2 / (1 / k[:, 1:] + 1 / k[:, :-1])
    return along, down, 2 * dz / dx * k[0], 2 * kz * dx / dz * k[:, 0]


def matrix(k, kz=1.0):
    """The cells' losses to each other, the stream and the top, for K = 1."""
    nx, nz = k.shape
    at = np.arange(nx * nz).reshape(nx, nz)
    along, down, stream, top = links(k, kz)
    a = np.r_[at[:-1].ravel(), at[:, :-1].ravel()]
    b = np.r_[at[1:].ravel(), at[:, 1:].ravel()]
    g = np.r_[along.ravel(), down.ravel()]
    diag = np.bincount(a, g, nx * nz) + np.bincount(b, g, nx * nz)
    diag[at[0]] += stream
    diag[at[:, 0]] += top
    return coo_array((np.r_[-g, -g, diag], (np.r_[a, b, at.ravel()], np.r_[b, a, at.ravel()]))).tocsc(), stream, top


class Section:
    """The section's modes. Exact in time; one solve serves every K and Sy."""

    def __init__(self, k, kz=1.0):
        nx, nz = k.shape
        self.dx, self.x = LONG / nx, (np.arange(nx) + .5) * LONG / nx
        self.z = (np.arange(nz) + .5) * DEEP / nz
        a, stream, top = matrix(k, kz)
        rhs = np.zeros((nx * nz, nx))
        rhs[np.arange(nx) * nz, np.arange(nx)] = top
        self.inside = splu(a).solve(rhs)  # head in each cell for unit head at each top
        self.to_stream = stream @ self.inside[:nz]
        loss = (np.diag(top) - top[:, None] * self.inside[np.arange(nx) * nz]) / self.dx
        self.asymmetry = np.abs(loss - loss.T).max() / np.abs(loss).max()
        self.rate, self.modes = eigh((loss + loss.T) / 2)
        self.start = self.modes.sum(axis=0)

    def run(self, K, Sy, times):
        """Head at the top (times, nx), m, and water sent to the stream so far (times), m3 per m of stream.
        The stream's water is the flow through the stream's own faces, not what is missing from store. `times` after the rain."""
        mu, t = K * self.rate / Sy, np.asarray(times, float)[:, None]
        assert t.min() >= WET_DAYS
        rise = -np.expm1(-mu * WET_DAYS) / mu
        unit = RAIN / WET_DAYS / Sy * self.start
        head = unit * rise * np.exp(-mu * (t - WET_DAYS))
        summed = unit / mu * (WET_DAYS - rise + rise * -np.expm1(-mu * (t - WET_DAYS)))
        return head @ self.modes.T, K * (summed @ (self.to_stream @ self.modes))

    def below(self, head, depth):
        """Head in the ground nearest `depth` m down, from head at the top."""
        nz = len(self.z)
        return head @ self.inside[np.argmin(abs(self.z - depth))::nz].T


def stepped(k, K, Sy, Ss, times, dt, kz=1.0):
    """The same by small time steps on every cell, with elastic storage Ss (1/m): a second way, that shares only `links`.
    Head at the top, water sent to the stream, and the worst water left unaccounted for, m3 per m."""
    nx, nz = k.shape
    dx, dz = LONG / nx, DEEP / nz
    a, stream, top = matrix(k, kz)
    n, at = nx * nz, np.arange(nx) * nz
    a = a.tocoo()
    r, c = n + np.arange(nx), np.arange(nx)
    whole = K * coo_array((np.r_[a.data, top, -top, -top], (np.r_[a.row, r, r, at[c]], np.r_[a.col, r, at[c], r])), shape=(n + nx, n + nx)).tocsc()
    store = np.r_[np.full(n, Ss * dx * dz), np.full(nx, Sy * dx)]
    out = np.zeros(n + nx)
    out[:nz] = K * stream
    # Two half steps each fully implicit, then extrapolated: second order, and no ringing at the start
    full, half = (splu((diags_array(store / s) + whole).tocsc()) for s in (dt, dt / 2))
    h, sent, worst, heads, flows = np.zeros(n + nx), 0., 0., [], []
    marks = {round(t / dt) for t in times}
    for i in range(1, max(marks) + 1):
        rain = np.zeros(n + nx)
        if i <= round(WET_DAYS / dt):
            rain[n:] = RAIN / WET_DAYS * dx
        one = full.solve(store * h / dt + rain)
        mid = half.solve(store * h * 2 / dt + rain)
        two = half.solve(store * mid * 2 / dt + rain)
        h = 2 * two - one
        sent += dt * out @ (mid + two - one)
        worst = max(worst, abs(store @ h + sent - RAIN * LONG * min(1, i * dt / WET_DAYS)))
        if i in marks:
            heads.append(h[n:])
            flows.append(sent)
    return np.array(heads), np.array(flows), worst


def exact(K, Sy, times, x, kz=1.0, flat=False, terms=4000):
    """Uniform ground solved on paper: modes sin(kx) cosh(kz). `flat` is the 1D limit, head alike at all depths."""
    m = (np.arange(terms) + .5) * np.pi / LONG
    s = np.sqrt(kz)
    mu = K / Sy * (m**2 * DEEP if flat else m * s * np.tanh(m * DEEP / s))
    t = np.asarray(times, float)[:, None]
    rise = -np.expm1(-mu * WET_DAYS) / mu
    head = RAIN / WET_DAYS / Sy * 2 / (LONG * m) * rise * np.exp(-mu * (t - WET_DAYS))
    held = Sy * head @ (1 / m)
    return head @ np.sin(np.outer(m, x)), RAIN * LONG - held
