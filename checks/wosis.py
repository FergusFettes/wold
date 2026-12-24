"""British soil profiles of WoSIS. Those of EU-SPADE are CC BY-NC, so they stay out of git, in data/raw/wosis_spade."""

import csv
from pathlib import Path


def rows(data, name: str) -> list[dict]:
    kept = [Path(d) / "wosis_spade" / name for d in data.raw.dirs]
    spade = next((p for p in kept if p.exists()), None)
    if spade is None:
        raise FileNotFoundError(f"wosis_spade/{name}, the EU-SPADE rows of WoSIS 2023-12")
    return [r for p in (data.file(name), spade) for r in csv.DictReader(open(p))]
