# House style

How wold is kept, so that weald, wights and palimpsest can be kept alike. Copy what is said here to be copied; follow the rest.

## Layout

| | |
|---|---|
| `src/<package>/` | the library. It imports no sister package. What others need of it is at the top level |
| `tests/` | made-up data only: a fresh clone passes with `uv sync && uv run pytest`, no downloads |
| `checks/` | scores against measurements: `cards.yaml`, `about.yaml`, `c<card>_<number>_<name>.py`, `data/`, `results/` |
| `experiments/` | records of what was run, a script and a `.yaml` of the same name. Kept as they ran, under the names that commits give them. What a sister package or a second kind of run needs moves into the library, and the old file calls it. What imports a sister package stays |
| `AGENTS.md`, `CLAUDE.md` | agent entry points (`CLAUDE.md` holds `@AGENTS.md`): repo-specific checks, data tiers and links to `wold/docs/protocol.md` and the shared exposure ledger |
| `docs/protocol.md` | canonical cross-repo validation, profile, calibration and ceremony rules (kept in `wold`, followed by `weald`, `wights` and `palimpsest`) |
| `docs/architecture.md` | how it is built now: one flow with named arrows, one table that names every module (a test holds it to the code), the rules that hold throughout |
| `docs/first-picture.md` | from a clone to a picture in three commands, tried in an empty folder. What can be fetched is fetched by a command, the rest is named with its reason |
| `docs/public.md` | everything the top level offers, each name in one line, with an example that runs |
| `scripts/same.py`, `same.json` | the proof of sameness |

## Shared by copy

Two files are written for any package and copied whole. Do not edit a copy: mend it in wold and copy it out again. Each needs yaml alone.

| File | What the package gives it |
|---|---|
| `src/wold/provenance/walk.py` | a `Book` in its own `provenance/__init__.py`: the package's name, the modules that hold rules, its tables of name: (value, source), upper-case names that are no rules, and `records.yaml`. `given` takes tables built elsewhere, `text_only` modules that cannot be imported alone, `statuses` more words for where a number comes from, such as `fitted` |
| `src/wold/cards.py` | `checks/cards.yaml`, and `checks/about.yaml`: whom the checks serve, and the function that opens raw files, if any |

Keep the copies honest with a test that holds the checksum of the file as copied, and the wold commit it came from beside it:

```python
COPIED = {"provenance/walk.py": "<sha256>", "cards.py": "<sha256>"}  # wold <commit>

def test_shared_files_are_as_wold_has_them():
    for name, mark in COPIED.items():
        assert hashlib.sha256((SRC / name).read_bytes()).hexdigest() == mark, f"{name}: change it in wold, then copy it"
```

They are not a package of their own: some 350 lines do not earn one, and leaning on wold for them would bring its map libraries along.

## Provenance

- Every number has a source, or is called what it is: `prior` (assumed), `measured` (fitted to measurements here), `adapted`, `published`; `fitted` where it was moved until the results looked right.
- `read` says how the source was read: `source`, `secondhand`, `unread`, `none`.
- A test fails when a modelling function, a number inside one, or a table in the listed modules has no record, or a record no longer fits the code. Private helpers (`_...`) containing no non-plain numeric literals do not need manual `plumbing` entries. List every module that holds a number.
- `<package> provenance paper/tables` writes the tables the paper prints; a test holds them to the code.

## The public face

- `import <package>` gives all that others use, found by looking in their code. `docs/public.md` lists it; a test holds list, page and types together.
- One test imports every path the sister packages use today. A name leaves that list when none of them uses it.
- A name that moves keeps its old place for a while and warns, by `__getattr__` in its old module.
- `tests/typed_use.py` uses the package as a stranger would. `ty check` runs on it and on `__init__.py`; the inside is not held to types.

## Writing the report

The report is read by people who have never seen the code. Write each sentence so that such a reader gets it the first time. The first version was read by one, and most of what stopped them is here.

- **Everyday words keep their everyday meaning.** If a word needs a private meaning, use the standard term or explain it where it first appears, and add it to "Words used in this report" (chapter 1) and Appendix E.

  | Do not write | Write |
  |---|---|
  | 0.98 m in the middle | a median of 0.98 m |
  | the sea's floor, a floor in the soil | the water table is kept at or above sea level; a watertight layer at the base of the soil. *Seabed* is the bottom of the sea |
  | building part, test part, a look | development set, test set, a scoring |
  | by name | as an option |
  | finds 32 %, 83 % right | finds 32 % of mapped peat; 83 % of what it calls peat is correct |
  | luck; dealt; mended; told, foretold; booked | chance; drawn at random; corrected; described, predicted; counted |

- **Give both sides of a comparison.** "1.19 times out for 1.25" becomes "wrong by a factor of 1.19, against 1.25 for the simplest rule". "35 % for 28" becomes "35 % instead of 28 %". A difference between two percentages is in percentage points.
- **Say what a number is a number of.** "Only sand and hard rock rest on two woods" becomes "only the values for sand and hard rock are based on measurements from two or more woods".
- **One idea to a sentence, and a list or a table for more than three results.** Start a hard section by saying what it found.
- **Explain a setting's name before using it.** Say what `lent` does, then call it `lent`.
- **No pull request numbers, seed numbers or variable names from a script.** Say what changed.
- **Put file names and gap numbers in brackets at the end of the sentence.** The PDF turns them into footnotes.
- **Write one to ten as words in running text,** and "two metres" where nothing is being measured against it. Keep digits in tables, equations, lists of results and comparisons.

This covers `paper/chapters/` and `paper/boundary.md`. Experiment records and the frozen scores keep the words they were written in; `PLAIN` in `scripts/paper.py` puts the scores plainly when the tables are printed.

## Settings

- What is made says how: a store's manifest and a run's `settings()` hold every option as plain values, a mark (hash) of each input, and the version and commit. A test makes the thing again from
  them and compares. Another holds that each argument of the call is among them.
- No call by place beyond four or five arguments. Rules that belong together are one frozen dataclass or `NamedTuple`, with defaults that are today's rules and a check of each name.
- Compiled kernels take named tuples and unpack them in their first lines. This costs no time.

## Lint and hooks

`[tool.ruff.lint]` and `.pre-commit-config.yaml` are copied from wold. No line length. `experiments/` and `checks/` are held to the basic rules only, since they are records. Hooks: ruff, types of the public face, no file over 1 MB.

`.github/workflows/quick.yaml` runs lint, types and all tests on made-up data: 4 minutes a run. A push starts nothing. It runs once a night after a day with commits, on pull requests and by hand, about 120 of the
free minutes a month. The long suite and the proof of sameness stay on the laptop, before each commit.

Coverage was measured once, on 24 December 2026: 75 % of lines, and more in truth, for compiled kernels are not seen. No target.

## Proof of sameness

`scripts/same.py` runs a handful of small pieces that between them touch every module, hashes each field, and names what differs. It takes under a minute. Every commit that is meant to change form only keeps every hash; a commit meant to change results writes new ones and says so. Show once that it can fail: move one constant by a part in a billion.

## Not worth doing

- Types throughout: over a hundred complaints inside wold, nearly all about options passed on as a dictionary, and no fault among those read.
- Loading modules only when asked for: the first import already needs most of them.
- Warnings on every deep import: the names did not move.
- Clearing out `experiments/`: 313 files, 60 of which lend a few lines to another. They are records, and none is imported by the library or by a sister package.
- Path edits in `checks/` and `experiments/`: they let one file run by itself. Tests have none.
