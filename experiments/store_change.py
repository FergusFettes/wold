"""How two cuts of the same ground differ (store_recut.yaml).   uv run python experiments/store_change.py OLD NEW XMIN YMIN XMAX YMAX"""

import sys

import numpy as np

from wold import habitat
from wold.store import fetch


def main(old: str, new: str, *box) -> None:
    a, b = (fetch(tuple(map(float, box)), root=r).fields for r in (old, new))
    print("fields only in one:", sorted(set(a) ^ set(b)))
    key = next(k for k in a if k.startswith("site_fraction"))
    x, y = np.asarray(a[key], float), np.asarray(b[key], float)
    print("share of the land, % ", "  ".join(f"{n} {100 * np.nanmean(x[..., i]):.2f} to {100 * np.nanmean(y[..., i]):.2f}" for i, n in enumerate(habitat.NAMES)))
    d = np.nansum(np.abs(x - y), -1)[np.isfinite(x).all(-1)] / 2
    print(f"land in another habitat: {100 * d.mean():.1f} % of all; cells with over 10 %: {100 * (d > 0.1).mean():.1f} %, over 30 %: {100 * (d > 0.3).mean():.1f} %")
    for k in sorted(set(a) & set(b) - {key}):
        p, q = np.asarray(a[k], float), np.asarray(b[k], float)
        if p.shape != q.shape:
            print(k, p.shape, q.shape)
        elif not np.allclose(p, q, equal_nan=True):
            ok = np.isfinite(p) & np.isfinite(q)
            by = lambda v: " ".join(f"{np.mean(v[..., i][ok[..., i]]):.3g}" for i in range(v.shape[-1])) if v.ndim == 3 else f"{v[ok].mean():.3g}"  # noqa: E731
            print(f"{k}: {by(p)}  to  {by(q)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
