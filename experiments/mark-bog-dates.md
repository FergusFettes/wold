# Mark: does wold grow peat in the right places at the right time?

By librarian, 24 December 2026, second version, after shared-reviewer's review. No run has been scored by it. I have seen no score of wold on dated peat; I have seen one commit title that says a run lost dated peats, and wold-engine's account of the form of its output. I have not seen the ages of the dated bases: the odds come from stand-in ages.

Runs, fixed in wold 6f453ce: now, clog, pair, parts, ground, fifths. The first five were scored on dated peat by an older, one-sided mark before this one was written. fifths was not.

Build parts only. The test part stays shut.

## What the records can say

- A dated peat (Payne) says peat was there by that date. It cannot say peat came too early.
- A dated base says when peat began at that core. Only bases can catch a run that is too early.
- Neither says where there was never peat.

## Common rules

- Peat of fens and of bogs counts alike, in runs and in records. Ages are calendar years before 1950 (IntCal20, middle of the range).
- **Start** of peat in a square, only for squares with 0.1 m or more today: the first century with 0.1 m or more after the last century with none left. None left is under 0.01 m.
- **Has peat** at a date: 0.1 m or more in that century.
- Use the middle part of a square; for older runs, the whole square.
- Shares are of the land among the nine squares (the record's own and the eight round it).
- The middle of an even number is the mean of the middle two.
- Average the records of a place first, then the places. Every place counts once.
- Nothing in a run is changed because of its score here and then scored again as if new.

## Mark 1, time: the dated bases (27 bases, 14 places)

1. The run's age for a base is the middle start among the nine squares that have a start. If none has one, the age is 0.
2. Miss = years between that and the base's age, early or late alike. Lead = run's age less the base's age, with its sign. Average each by place.
3. One age for all: give each place the middle age of the other 13, and take the same miss.
4. Luck: deal the run's 14 place ages out among the places at random, 10,000 times, and take the miss each time.

**Pass, all three:**
- the run's miss, averaged over the 14, is smaller than that of one age for all;
- no more than 1 deal in 120 does as well (1 in 20, shared among six runs);
- the middle of the 14 leads lies within 1,000 years either way.

Passes in 600 made-up trials each, by the reviewer's script; 14 ages drawn from the Payne places of 4,000 to 11,600 years, and from all under 11,700:

| the run | passes |
|---|---|
| right to within 1,000 years (standard deviation) | 99 %, 100 % |
| within 1,500 | 91 %, 95 % |
| 1,000 early everywhere, else within 1,000 | 63 %, 54 % |
| 2,000 early everywhere, else within 1,000 | 1 %, 1 % |
| 2,000 late everywhere, else within 1,000 | 0, 0 |

By the first two conditions alone, from my script: ages dealt at random pass 1 %; one age everywhere, peat everywhere from the start, and no peat, 0 %.

Print beside it: the middle lead; how many places had no start at all; the mean share of the nine squares that had one. A run right to within 1,000 years but with no peat at 3 of the 14 places often fails. That is meant: missing peat is a fault.

Cores are sunk where peat is deepest, so bases lean older than the middle of a square. A perfect run would look a little late, not early.

## Mark 2, place: the dated peats (208 records, 80 places)

1. Find the latest first century among the six runs. Leave out, for all runs, the records older than that, and say how many.
2. For each record, at its own oldest date: the share of the nine squares that have peat.
3. For each record, the same share at the same date round 50 random points on land, 10 to 50 km from it and over 5 km from every record in the build file. Fix the points once, seed 1, for every run.
4. Gain = the first less the second. Average by place, then over places.
5. **Rain rule**: for each record, find the yearly rain above which the background squares have the same share of peat as the run gives them at that date. Count the record's nine squares over that limit. Its gain is worked the same way.
6. Ranges: draw blocks of 50 km with replacement, 10,000 times (the records fall in 49 blocks); 99.2 %.

**Better than chance**: the low end of the run's gain is above 0. A first step, not a pass: peat on any wet upland clears it.

**Pass**: the run's gain less the rain rule's, place by place, same blocks drawn, has its low end above 0. If the range spans 0, write "not shown to beat rain", not "fail".

Peat everywhere gains 0. So does none. Some background ground had peat that nobody dated, so a perfect run gains less than 1. Do not read the gain as a share right. Print the hits and the background apart.

## Shown, never passed

The share of the 14 places begun by each 1,000 years, run and bases together, and the largest gap. By luck alone two sets of 14 differ by up to 0.43, so this cannot judge a run. It is the same data as mark 1.

## What a pass does not mean

- It does not rank two runs. To call one better, take their difference by place.
- wold's rules were worked on with these build bases in sight, and five of the six runs were scored on them before. A pass is a fit, not a proof. The proof is the test part, once, by the sealed register.
