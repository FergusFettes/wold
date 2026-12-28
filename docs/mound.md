# Channel distance and drainage (#63)

Forecast (building, synthetic, starting at e23f372). On a uniform strip
of length L from stream to divide, mean distance to the stream is L/2.
The slowest mode has wave number π/(2L). Using the mean in place of L
should give four times the flat drainage rate in tight soil, deep bog
peat and loose surface peat at the same water level.

Require the engine's storage time to match the reciprocal of
Hillslope.late_rate within one part per million for a flat 0.5 m slab
of loam and for deep bog peat at mean distances of 75, 150 and 300 m.
For loose peat compare the initial loss from full storage over a short
step with surface transmissivity times head times squared wave number
(within one part per thousand). Keep slope drainage unchanged.
These deterministic checks test geometry alone.
