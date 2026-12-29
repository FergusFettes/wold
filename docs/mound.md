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

## Slope flow after the correction (building, #63)

For uniform recharge R on a strip of thickness D, integrate
K(D h′ + s h) = R(L − x) from the stream (h = 0) to the divide.
Mean residence time is specific yield times mean h divided by R.
It approaches Sy L²/(3 K D) on flat ground and Sy L/(2 K s) when
slope dominates. The late recession of a flat slab still uses π²/4.
These are different questions about the same strip.

Pass `double_slope=PROFILES["integration"].double_slope` to Engine or
history.peat.bogs to try the latter slope limit. The uniform-recharge
argument is for a linear slab. Applying the same multiplier to the
transmissivity of loose peat is a prior. The tight-ground map stays
fixed. Floodplain half-widths, deep peat seepage and the mound term
are unchanged.

On 300 m of 0.5 m loam the ratio of model rate to reciprocal residence
time is 0.822 on flat ground in both arms. At 5% it moves from 0.540
to 1.039. In a separate loose-peat balance with the same dimensions,
2 mm/day for 100 days at 0.01 day intervals, mean depths over the last
ten days move from 132 to 152 mm and 173 to 194 mm at 5% and 20%.
The proposed strip targets are 160 and 203 mm. Both pass narrowly
and both remain shallow. This isolates _shed from evaporation and deep
seepage. It is no test of seasonal water levels against field measurements.

`history.peat.bogs(bound_peat=True)` limits the aerated path through
which litter travels each month to the thickness of the modelled bog
(at least 0.30 m including litter). When the reported monthly mean
table lies below the floor, all old peat counts as exposed for that
month. This retains aerobic loss even when the path is capped. It
cannot distinguish a short dry spell from continuous exposure inside
a month. Before bog formation the mineral rule stands. Water storage,
reported depths and root wetness respond only through later changes
in peat, never by inventing water at the floor.
