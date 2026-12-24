"""Each lake of sources/lakes.yaml as the cutter gives it back, against the size surveyed (dammed_lakes.yaml, the store's test).

uv run python experiments/dammed_shapes.py     a minute; WOLD_RAW_PATH set"""

import time

from wold.sources import Raw
from wold.sources.ground import DAMMED, VMD, _dammed, _lake_before

t, path = time.time(), Raw.default(download=False).get("os_vmd", VMD)
total = 0.0
for name, v in _dammed().items():
    lake, code = _lake_before(path, name) or (None, 0)
    km2 = lake.area / 1e6 if lake else 0.0
    total += km2
    print(f"{name:24} surveyed {v['km2'] or float('nan'):6.2f}  given {km2:6.2f} km2  {km2 / v['km2'] if v['km2'] else float('nan'):5.2f}  {DAMMED[code]}{'  touched before' if v.get('touched') else ''}")
print(f"in all {total:.0f} km2, {time.time() - t:.0f} s")
