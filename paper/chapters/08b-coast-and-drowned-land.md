### 8.2 The coast through time

**Land is what stands above the sea of its day.** For each century, a square of 1 km is sea if its height is under the sea's level there and the sea can reach it from the edge of the map (`wold.history.coast`; `experiments/coast.yaml`).

- *Height* is that of the national store where there is land today, and of GEBCO's 2024 grid of the sea floor elsewhere.
- *The sea's level* by thousand years and place is that of Bradley et al. (2011), as the PALTIDE data give it (Scourse et al. 2024; CC BY 4.0), with straight lines between dates.
- *What is left out.* The sea floor is today's. No bank, mud or cliff has moved, so where the sea has laid mud since, the model floods the land too late or too early by an amount nobody has measured here.

Land nearer to Britain than to Ireland, Man or the Continent, against today's (`experiments/coast.py`):

| Years ago | 11,000 | 10,000 | 9,000 | 8,000 | 7,000 | 5,000 |
|---|---:|---:|---:|---:|---:|---:|
| Land, times today's | 1.29 | 1.21 | 1.16 | 1.09 | 1.04 | 1.02 |

![Land that is sea today, at four dates](../figures/coast.png)

*Figure 8.3. The coast by this rule on the national map, which ends in the North Sea; land beyond its edge is not drawn. No dated shoreline has been set against it. Today's land: Contains OS data © Crown copyright and database right. Sea floor: GEBCO 2024. Sea level: PALTIDE (CC BY 4.0). Numbers: `figures/coast.csv`.*

**When Britain was last joined to its neighbours** was worked out on a wider map, as far east as Denmark (`experiments/frontier.py`). The range is for a sea 3 m lower to 3 m higher and at spring tide; the 3 m are assumed.

| Side | Last joined, years ago | Range |
|---|---:|---|
| south, Land's End to Dungeness | 10,400 | 10,100 to 10,900 |
| south-east, to Lowestoft | 10,300 | 10,100 to 10,700 |
| east, to Duncansby | 8,900 | 8,600 to 9,500 |
| west, to Ireland | not since 11,700, where the runs begin | |

*No dated shoreline or parting has been set against these.* The tide has cut the strait of Dover deeper since it opened, which would make the true parting later than this. Mud laid in the North Sea would make it earlier.

### 8.3 Land the sea has taken

**Some 65,000 squares of Britain at 11,700 years ago are sea today.** A run can start on them, by name. What they were like is a guess (`wold.history.drowned`; rule `land the sea has taken`):

1. *Height* is the sea floor's.
2. *Drift* is what the BGS map of the offshore Quaternary at 1:250,000 says of the uppermost unit laid before the ice was gone; else the material on BGS's offshore factor map; else that of the nearest square with a name. Mud and sand laid since the ice are passed over.
3. *Everything else* is borrowed whole from one square of today's lowland, under 100 m: habitat shares, slopes, soil, rock and heights over the stream. The lender is drawn from the 30 or so squares nearest in slope on the same drift. No lowland today is clay of ice lakes, so that borrows from any lowland but ground laid since the ice.
4. *Climate* is that of the nearest land.

**Between 13 and 28 % of the drowned land comes out as floodplain,** against 9 % of today's land. The range is for how far the sea has smoothed its floor: 28 % as the floor lies, 18 % if it was 0.1° steeper before, 13 % if 0.2° (`experiments/coast.yaml`).

**No river is known there.** Old channels were sought in the shape of the sea floor and not found (chapter 13). So water passes from each square to the lowest beside it.

*What it can and cannot carry.* It lets trees and beasts walk in over ground that is gone. Its woods, bogs and floods are not evidence of anything. It has never been scored, and stores that hold it stay on the machine that made them.
