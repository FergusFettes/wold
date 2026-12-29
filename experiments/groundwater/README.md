# What does a hill have to remember?

Put the same amount of water on two 50 m hills. On one, put it 20 m from the stream.
On the other, divide it between 5 and 45 m so that both hills have the same mean
time to drain, eight days. [Run the pair](same_clock.yaml) and ask how much has left.

| Starting water | Day 1 | Day 5 | Day 10 |
| --- | ---: | ---: | ---: |
| One pulse | 15.8% | 53.9% | 72.1% |
| Two pulses | 31.8% | 51.7% | 70.4% |

For a ten-day water budget those hills look much alike. For tomorrow's flood the
second delivers twice as much. Each experiment below asks what information we can
discard for a particular prediction, at a stated tolerance.

These are **building** studies on invented ground. Each link gives the question,
assumptions, command and original verdict. The numbers describe these hills only.

## Where the water sits

| Experiment | What changes the answer |
| --- | --- |
| [A band of clay](clay_band.yaml) | Moving the same resistance from the stream to the divide cuts the time to drain half the water from 158 days to 4.9. |
| [Equal drainage times](same_clock.yaml) | The nearer pulse dominates the first day even when the mean time agrees. |
| [How many stores?](near_store.yaml) | To keep tomorrow's error below five percentage points takes ten well-placed stores, or just two if each keeps the centre of its water too. |
| [Yesterday's flow](rain_memory.yaml) | Yesterday's drainage helps with older, uniform storms. Fresh rain can hide their contribution. |
| [Reading the gauge](gauge_clock.yaml) | For a five per cent relative error bound, a month of history can make six-hour readings useful. With only a day of history the hardest case needs 13-minute readings. |

## How Wold drains a hill

| Experiment | What changes the answer |
| --- | --- |
| [Length of the strip](mound_length.yaml) | Using half the stream-to-divide distance makes the mound drain four times too fast. |
| [Fast and slow water](two_clocks.yaml) | One fast store cannot match both fresh and old storms. Even the best fresh rate depends on the time step. |
| [Slope and length](mound_slope.yaml) | Changing the driving slope separately improves the sloping strip fit and exposes a sensitivity in thin peat. |
| [When the bog empties](empty_bog.yaml) | Litter reaching the floor and old peat exposed to air respond differently to a dry spell. |

Wold corrected the mound distance in #77. In the original comparisons, `now`
means the old half-length calculation, which the scripts reconstruct for replay.
`strip` uses the full length. Doubling the driving slope remains a separate
experiment. This collection leaves the engine and its defaults alone.

## Which rain matters?

| Experiment | What changes the answer |
| --- | --- |
| [Rhythm](rain_beat.yaml) | Five stores miss the swing in flow by 10.7% at a 30-day period and 2.9% at 90 days. |
| [Reach](rain_reach.yaml) | For the tested 30-day cycle, the first three diffusion lengths from the stream matter most. |
| [Moving storms](rain_wave.yaml) | Reversing a slow storm changes runoff even with the same gauge record. |
| [Wet days](rain_days.yaml) | Long gaps alter peat growth. The [soil experiment](../rain_days.yaml) asks a different question. |
| [Order of showers](rain_order.yaml) | Swapping shower sizes while keeping the gaps can turn peat growth into loss. |
| [One pulse per day](rain_events.yaml) | Daily pulses and daily steps preserve long-term peat growth within tolerance while biasing runoff. |
| [An alarm for drought](dry_alarm.yaml) | Even a perfect prediction of when the store empties misses the earlier drying of moss. |
| [Gradual drying](soft_moss.yaml) | Smoothing the moss threshold over 10 cm changes growth by at most 0.0055 mm a year. |

## Roots, air and old peat

| Experiment | What changes the answer |
| --- | --- |
| [Two stores](two_pockets.yaml) | Total water alone cannot pin down monthly uptake to within 2 mm. Its division between soil and groundwater matters. |
| [Slow roots](slow_roots.yaml) | A daily limit can bring first unmet demand forward from day 11 to day 5 while changing monthly uptake by just 0.03 mm. |
| [Short roots](short_roots.yaml) | Cutting direct access from 30 to 25 cm leaves more water to protect peat and reduces uptake by up to 7.6 mm. |
| [A thin film](thin_guard.yaml) | Gradual protection over the last 2 mm of water keeps nine tenths of the benefit of shorter roots, yet can change whether peat grows. |
| [Air enters slowly](slow_air.yaml) | With instant rewetting, an eight-day drought gives about six days of aeration. Four two-day spells give about three. |
| [Air leaves slowly too](trapped_air.yaml) | Equal delays almost cancel. Using monthly temperatures for decay instead of the annual mean turns growth into loss in six of 72 runs without a lag. |

## What could a well tell us?

On 120 synthetic hills, fit the range of underground conditions consistent with
streamflow, then add a shallow well 60 m uphill. Predict the water level at 75 m,
which the fit never sees.

| Experiment | Median width of the predicted range from flow alone | With the well |
| --- | ---: | ---: |
| [Unknown specific yield](inverse/pair.yaml) | 4.20 cm | 0.96 cm |
| [Unknown recharge fraction and delay, day 30](inverse/recharge.yaml) | 13.74 cm | 2.21 cm |

The well narrows the forecast even when several underground layouts still fit.
The danger is assuming the same fraction of the next storm reaches groundwater.
When that fraction changed and the fit held it fixed, only 86 of 120 ranges
contained the true water level on day 35.

## Replay from the repository root

```sh
uv run python experiments/groundwater/same_clock.py pairs
uv run python experiments/groundwater/mound_length.py pair
uv run python experiments/groundwater/trapped_air.py table
uv run python experiments/groundwater/inverse/replay.py pair
uv run python experiments/groundwater/inverse/replay.py recharge
```

Omit the last argument on a forward experiment to run all its parts. The inverse
commands generate the hills, fit and score in a temporary directory. The two
inverse records also give separate commands for the controlled pairs and solver
checks. No maps or field observations are needed.
