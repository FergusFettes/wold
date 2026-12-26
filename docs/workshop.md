# For those who work on wold

This repository has been public since 26 December 2026, and its data are at https://huggingface.co/datasets/fergusfettes/wold-gb.

## Where things are

| | |
|---|---|
| Scores against measurements, planned ones too | [checks/SCORECARDS.md](../checks/SCORECARDS.md); what no check can tell is in [checks/LIMITS.md](../checks/LIMITS.md) |
| Every rule and number, with its source | [paper/tables](../paper/tables), written by `uv run wold provenance paper/tables` from `src/wold/provenance/records.yaml` |
| The report | `paper/chapters`, built into `paper/methods.md` by `uv run python scripts/paper.py` |
| What stands between the data and a release | [release-blockers.md](release-blockers.md). `wold release build` lays a store out as a data hub expects, `wold release check` says what is wrong with it |
| What goes into the public copy | `scripts/public.yaml`; `uv run python scripts/public_copy.py` says what is still open |
| Which places are building, test or sealed | `checks/data/*_split.csv` |

## Logging experiments

A commit that states, settles or withdraws an experiment ends with a block, forecast and result in separate commits:

```
Experiment: flood-soak
Verdict: forecast | adopted | off | failed | open | withdrawn
Finding: one line, with the number and what it is held against
Relies-on: other-experiment, weald:its-experiment
Replaces: older-experiment
```

A correction is a new commit with a new block (`git commit --allow-empty`), never an edit.

## With weald beside it

`uv run --with-editable ../weald pytest tests/test_switches.py tests/test_weald.py`. On a cut store: `WOLD_REAL_TILES=out/humber-1km uv run --with-editable ../weald pytest tests/test_weald.py -k real`.

## The history

Rewritten on 26 December 2026. Out of every commit: the 98 soil profiles of EU-SPADE (CC BY-NC 4.0), older values of sealed rows, `paper/private/`, `drafts/`, home folders and a work address.
Figures made with `trace_ii` and the `hadcm3_raw` climates, whose makers state no licence, read `xx`; the words round them stand. Pages that point to `paper/private/` mean the private archive, `wold-archive`.
Commits have new marks. Logs, experiments and the names of stores (`gb-01851de`) give the old ones: [old-commits.txt](old-commits.txt) has old and new side by side.

## To PyPI

Raise the version (`uv version --bump minor`), commit, push `main`: `.github/workflows/publish.yml` publishes a version that PyPI does not have, once `UV_PUBLISH_TOKEN` is among the repository's secrets. A version on PyPI can
never be replaced. A new release of the data wants `VERSION` in `src/wold/hub.py` moved first.
