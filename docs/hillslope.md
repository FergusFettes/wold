# How much water reaches the stream tomorrow?

Open [the interactive hillslope](../examples/hillslope/index.html) locally and slide from day zero to day ten. The browser independently steps the same finite volumes with Crank–Nicolson. Run `node examples/hillslope/check.mjs` to check it against the continuous solution.

Put the same extra water near the stream and near the divide. The two strips have the same total storage. How long before that number alone predicts the next day's drainage?

```python
import numpy as np
from wold.physics import Hillslope

hill = Hillslope(length_m=50, conductivity=5, thickness_m=2, yield_fraction=0.1)
edges = np.linspace(0, 50, 201)
for centre in (8, 42):
    h = hill.pulse(edges, centre_m=centre, half_width_m=8, volume=0.2)
    run = hill.drain(edges, h, [0, 1, 10, 11])
    print(1000 * (run.drained[[1, 3]] - run.drained[[0, 2]]))
    print(1000 * run.stored[[0, 2]] * -np.expm1(-hill.late_rate))
```

The first line for each hill gives outflow on days 0–1 and 10–11 in litres per metre of stream. The second uses only the water remaining at the start of each forecast. To try two unequal stores, replace the edges with `[0, 15, 50]` and regenerate the pulse.

## What is solved

A small rise in groundwater head h above a steady background obeys S ∂h/∂t = K b ∂²h/∂x² on a uniform strip of length L. Specific yield S is dimensionless, K is conductivity in m/day and b is saturated thickness in metres. The stream holds h at zero. No water crosses the divide. Rain, roots, evaporation and surface flow are absent.

Each cell holds S times its width times its mean head. Flow across a face is K b times the head difference divided by the distance between centres. At the stream the distance is half a cell. The solver decomposes the resulting linear system into independently decaying modes and integrates outlet flux over time. Grid spacing sets the spatial error. Output times can be irregular. Use small grids since storing all modes costs space proportional to the square of the cell count.

The slowest continuum mode has shape sin(πx/2L) and rate K b (π/2L)² / S. Faster modes decay away. Once they have, **current** storage predicts tomorrow's flow. The initial total alone still cannot tell us how much water survived to that point.

All values here are synthetic choices. This laboratory runs separately from the monthly engine and changes no release profile.
