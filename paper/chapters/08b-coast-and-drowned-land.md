### 8.2 The coast through time

**A place counts as land if it stands above the sea level of its time.** For each century, a square of 1 km is sea if its height is below the sea level there and the sea can reach it from the edge of the map (`wold.history.coast`) (`experiments/coast.yaml`).

- *Height* comes from the national store where there is land today, and from GEBCO's 2024 grid of the seabed elsewhere.
- *Sea level* for each thousand years and place is that of Bradley et al. (2011), as given in the PALTIDE data (Scourse et al. 2024; CC BY 4.0), with straight lines between dates.
- *What this leaves out.* The seabed is today's. No sandbank, mud or cliff has moved. Where the sea has laid down mud since, the model floods the land too late or too early, by an amount that nobody has measured here.

The table gives the area of land nearer to Britain than to Ireland, the Isle of Man or the Continent, compared with today's (`experiments/coast.py`):

| Years ago | 11,000 | 10,000 | 9,000 | 8,000 | 7,000 | 5,000 |
|---|---:|---:|---:|---:|---:|---:|
| Land, times today's | 1.29 | 1.21 | 1.16 | 1.09 | 1.04 | 1.02 |

![Land that is sea today, at four dates](../figures/coast.png)

*Figure 8.3. The coast by this rule on the national map, which ends in the North Sea; land beyond its edge is not drawn. It has not been compared with any dated shoreline. Today's land: Contains OS data © Crown copyright and database right. Seabed: GEBCO 2024. Sea level: PALTIDE (CC BY 4.0). Numbers: `figures/coast.csv`.*

**When Britain was last joined to its neighbours** was calculated on a wider map, as far east as Denmark (`experiments/frontier.py`). The range covers a sea from 3 m lower to 3 m higher, and at spring tide; the 3 m are assumed.

| Side | Last joined, years ago | Range |
|---|---:|---|
| south, Land's End to Dungeness | 10,400 | 10,100 to 10,900 |
| south-east, to Lowestoft | 10,300 | 10,100 to 10,700 |
| east, to Duncansby | 8,900 | 8,600 to 9,500 |
| west, to Ireland | not since 11,700, where the runs begin | |

*These dates have not been compared with any dated shoreline or separation.* The tide has cut the strait of Dover deeper since it opened, which would make the true separation later than this. Mud laid down in the North Sea would make it earlier.

### 8.3 Land the sea has taken

**Some 65,000 squares that were part of Britain 11,700 years ago are sea today.** As an option, a run can start with them as land. What they were like is a guess (`wold.history.drowned`; rule `land the sea has taken`):

1. *Height* is that of the seabed.
2. *Loose deposits* come from the BGS map of the offshore Quaternary at 1:250,000, using the uppermost unit laid down before the ice was gone. Where that is missing, the material on BGS's offshore factor map is used, and failing that, that of the nearest square with a name. Mud and sand laid down since the ice age are ignored.
3. *Everything else* is copied as a whole from one square of today's lowland, under 100 m: habitat shares, slopes, soil, rock and heights above the stream. That square is drawn at random from the 30 or so with the most similar slope on the same deposit. No lowland today is made of clay from ice lakes, so squares of that kind copy from any lowland except ground laid down since the ice age.
4. *Climate* is that of the nearest land.

**Between 13 and 28 % of the drowned land comes out as floodplain,** against 9 % of today's land. The range depends on how far the sea has smoothed its bed: 28 % if the bed was always as it is now, 18 % if it was 0.1° steeper before, 13 % if 0.2° (`experiments/coast.yaml`).

**No rivers are known there.** We looked for old channels in the shape of the seabed and did not find them (chapter 13). So water passes from each square to the lowest one beside it.

*What this is good for.* It lets simulated trees and animals spread over land that no longer exists. Its woods, bogs and floods are not evidence of anything. It has never been scored, and stores that include this land are not published.
