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

## Result (building)

All nine checks in tests/test_engine.py failed before the correction
and passed after it. For mean distances of 75, 150 and 300 m the loam
times rose from 2,235.0, 8,940.1 and 35,760.4 days to 8,940.1,
35,760.4 and 143,041.7 days respectively. Both loam and deep peat
matched the continuum times. The largest relative error in initial
loose peat loss over 0.00001 day was 0.002 % (75 m).

Earlier bog, tight soil and perched layer runs used the shorter length
for mound drainage. The factor of four applies to that component at a
fixed head. Neither total discharge on slopes nor peat accumulated
through history follows from that ratio.
