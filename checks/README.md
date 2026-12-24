# Checks

`wold cards` runs every file here and prints the scorecards. `wold cards 5` runs one card, `wold cards 5.5` one check.

One check is one file, `c<card>_<number>_<name>.py`, with one dict and one function. Copy `c5_5_hill_gusts.py`. The id must be listed in `cards.yaml`.

```python
CHECK = dict(
    id="5.5",
    mark="typical error under 12 %",  # the pass mark in words
    data=["checks/data/german_*.csv"], licence="CC BY 4.0, ...",
    kind="split",                     # open, split (see below), spent (used up), look (reported, never judged)
    parts=["build", "test"],          # split only; add "sealed" when there are 30 places or more
    expected="12 to 14 %",            # written before the first run
    levels=["full"],                  # any of quick, standard, full
    minutes=1,                        # over 1, it runs only with --slow
)

def run(level, data):
    path = data.file("mine.csv")      # small files in checks/data
    data.part                         # which part to score: "build", "test" or "sealed"
    big = data.raw.get("source", "path")  # raw sources in the registry
    return dict(value=0.109, unit="log error", passed=True, baseline=0.256, n=14, parts={"mean": 0.01}, note="")
```

- **value**: one number. Lower is better, unless you return `better="higher"`.
- **baseline**: what the simplest rule scores: the old rule, or random. A pass that does not beat it prints PART. Return `partial=True` when only some of the check is covered.
- **passed**: `None` for a check that is only reported.
- A check set aside says so in `cards.yaml`: `parked: why` or `void: why`. It prints PARKED or VOID with the reason, needs no file, and is not run.
- Missing data prints NOT RUN and an error prints BROKEN. Neither is a pass. Let `FileNotFoundError` through.
- Results go to `results/<id>.jsonl`, added to and never rewritten. Commit them. "Better" and "worse" are against the last commit.
- A check scores wold's own code: import it, do not copy it. It may not change wold.
- Seeds are fixed, so the same code gives the same number.
- Data in `checks/data` must be small, open, and named with its source in `licence`.
- Data that may not be passed on stays out of git. Read it with `data.raw` from the ignored raw folder, so the check prints NOT RUN without it. This holds for the National River Flow Archive; put "Data from the UK National River Flow Archive" in `licence`.
- No deleting with wildcards. Runs of over 10 seconds go through the shared queue.

## Splitting data

- `wold.cards.deal(places, seed)` deals whole places: 45 % build, 45 % test, 10 % sealed. Under 30 places, half and half with none sealed. Call it before any value is read, and store the answer beside the data.
- **build**: fit, browse and plot as you like.
- **test**: scored on every run. Never fit to it, and never look at its places one by one. Each new version of the code that scores it counts as a look, printed with the result.
- **sealed**: opened only for a release, with `--release`, from a committed file.
