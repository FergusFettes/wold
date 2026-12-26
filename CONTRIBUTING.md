# Contributing

Bugs, wrong numbers and better sources are all welcome as issues or pull requests.

```sh
uv sync
uv run ruff check
uv run ty check src/wold/__init__.py tests/typed_use.py
uv run pytest        # made-up data, no downloads; a few minutes
```

- **Every number needs a source.** Rules and constants are recorded in `src/wold/provenance/records.yaml`; a test fails if one is missing. An assumed number is fine if it is called `prior`.
- After a change to `src/wold/engine/params.py` or `water.py`, run `uv run python scripts/compiled_with.py`, or numba goes on using the old code.
- `paper/methods.md` is built. Edit `paper/chapters/`, then run `uv run python scripts/paper.py`. `uv run wold provenance paper/tables` writes the tables.
- [House style](docs/house-style.md) says how the rest is kept.

## Data kept for testing

Places in `checks/data/*_split.csv` are dealt into three parts:

- **build**: fit to it and look at it as you like.
- **test**: only scored. Do not fit to it, tune on it or look at its places one by one.
- **sealed**: opened only for a release. Please leave it alone.

The lists are public so that scores can be repeated; the rule rests on trust. If you have looked at test places, say so in the pull request. For a change to a rule, write what you expect before you run its check: [checks/README.md](checks/README.md) has the form.
