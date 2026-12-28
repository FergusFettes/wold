"""Linearised groundwater drainage between a fixed stream and an impermeable divide."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal


@dataclass(frozen=True)
class Drainage:
    """One row per requested day. Volumes in m³ per metre of stream, discharge per day."""

    head_m: np.ndarray
    stored: np.ndarray
    discharge: np.ndarray
    drained: np.ndarray


@dataclass(frozen=True)
class Hillslope:
    """Uniform strip unless cell conductivities are supplied. Conductivity in m/day, specific yield dimensionless."""

    length_m: float
    conductivity: float
    thickness_m: float
    yield_fraction: float

    def __post_init__(self):
        for x in (self.length_m, self.conductivity, self.thickness_m, self.yield_fraction):
            if not np.isfinite(x) or x <= 0:
                raise ValueError("hill dimensions, conductivity and yield must be finite and positive")
        if self.yield_fraction > 1:
            raise ValueError("specific yield cannot exceed one")

    @property
    def late_rate(self) -> float:
        """Slowest uniform continuum decay rate in inverse days."""
        return self.conductivity * self.thickness_m / self.yield_fraction * (np.pi / (2 * self.length_m)) ** 2

    def pulse(self, edges_m, centre_m: float, half_width_m: float, volume: float) -> np.ndarray:
        """Cell mean heads from a raised cosine with integral volume m³/m."""
        edges, dx = self._grid(edges_m)
        if not np.isfinite([centre_m, half_width_m, volume]).all() or volume < 0 or half_width_m <= 0:
            raise ValueError("need finite pulse, positive half-width and nonnegative volume")
        if centre_m < half_width_m or centre_m + half_width_m > self.length_m:
            raise ValueError("pulse must fit on the strip")
        u = np.clip((edges - centre_m) / half_width_m, -1, 1)
        return volume * np.diff(u + np.sin(np.pi * u) / np.pi) / (2 * self.yield_fraction * dx)

    def _grid(self, edges):
        edges = np.asarray(edges, dtype=np.float64)
        if edges.ndim != 1 or edges.size < 2 or edges[0] != 0 or edges[-1] != self.length_m or not np.all(np.diff(edges) > 0):
            raise ValueError("edges must increase from zero at the stream to the divide")
        return edges, np.diff(edges)

    def drain(self, edges_m, head_m, days, *, cell_k=None) -> Drainage:
        """Solve finite volumes exactly in time at the supplied elapsed days, in input order."""
        _, dx = self._grid(edges_m)
        head = np.asarray(head_m, dtype=np.float64)
        t = np.asarray(days, dtype=np.float64)
        if head.shape != dx.shape or not np.isfinite(head).all() or np.any(head < 0):
            raise ValueError("one finite nonnegative excess head per cell")
        if t.ndim != 1 or not t.size or not np.isfinite(t).all() or np.any(t < 0):
            raise ValueError("supply a vector of finite nonnegative days")

        rates, modes, outlet = self.spectrum(edges_m, cell_k=cell_k)
        capacity = self.yield_fraction * dx
        root = np.sqrt(capacity)
        weights = modes.T @ (head * root)
        decay = -np.outer(t, rates)
        h = ((np.exp(decay) * weights) @ modes.T) / root
        # Integrate the stream flux independently of the change in storage.
        drained = -np.expm1(decay) @ (weights * modes[0] * outlet / (root[0] * rates))
        # Cancellation in the fast modes can leave a dry cell a few ulps below zero.
        np.maximum(h, 0, out=h)
        np.maximum(drained, 0, out=drained)
        h[t == 0] = head
        return Drainage(h, h @ capacity, h[:, 0] * outlet, drained)

    def spectrum(self, edges_m, *, cell_k=None):
        """Rates, capacity-weighted modes and outlet conductance for optional cell K (m/day)."""
        _, dx = self._grid(edges_m)
        # Each face joins two half cells. At the stream only the first half cell resists flow.
        k = np.full_like(dx, self.conductivity) if cell_k is None else np.asarray(cell_k, dtype=float)
        if k.shape != dx.shape or not np.isfinite(k).all() or np.any(k <= 0):
            raise ValueError("one positive finite conductivity per cell")
        resistance = dx / (2 * k * self.thickness_m)
        outlet = 1 / resistance[0]
        links = 1 / (resistance[:-1] + resistance[1:])
        capacity = self.yield_fraction * dx
        root = np.sqrt(capacity)
        # Weight by sqrt(capacity) so the diffusion operator is symmetric even for unequal cells.
        diag = (np.r_[outlet, links] + np.r_[links, 0]) / capacity
        rates, modes = eigh_tridiagonal(diag, -links / (root[:-1] * root[1:]))
        if rates[0] <= 0:
            raise ArithmeticError("cell widths do not resolve a positive drainage rate")
        return rates, modes, outlet
