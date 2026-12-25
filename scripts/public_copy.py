"""The files that may be shown, copied to a new folder: those that scripts/public.yaml names and no others. No history, no repository, nothing sent.

uv run python scripts/public_copy.py NEW_DIR     from the last commit; stops at the first fault. Without NEW_DIR it only says what is wrong and what waits.
In the list: `never`, what holds results that may not be shown; `waits`, files that stay till they are mended; `may`, words that stand in a file with the librarian's leave;
`open`, files that go and have a fault still to be settled: the copy is not made while there is one"""

import csv
import fnmatch
import io
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).parents[1]
LIST = "scripts/public.yaml"
NOWHERE = r"\b2,531|National Soil Inventory|\bNSI\b|pits_gley|gleyed pits|pits in England"  # counts and results of soil pits that stay unless `may` names them
SOURCES = r"hadcm3.raw|trace.?ii\b|trace-21k-ii|trace21k|_sealed|landis"  # code may read these; a page, table or log that names them may hold what came of it
READS = ("src/", "tests/", "checks/*.py", "scripts/*.py")
PERSONAL = r"/Users/(?!someone)\w|/home/[a-z]|fergus@|tree-lib|orchestrator|worldtree|\bsim:\d"
TEXT = (".py", ".yaml", ".yml", ".md", ".toml", ".json", ".jsonl", ".txt", ".sh", ".lock", ".csv", ".cff", "")
KEPT = {"sealed", "test"}


def rules() -> dict:
    return yaml.safe_load((ROOT / LIST).read_text())


def tracked() -> list[str]:
    return subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout.split()


def named(files: list[str], patterns) -> set[str]:
    return {f for f in files for p in patterns if fnmatch.fnmatchcase(f, p) or p.endswith("/") and f.startswith(p)}


def kept_rows(path: str, raw: bytes) -> bool:
    """Whether a table says of any row that it is kept for a test."""
    if path.endswith(".csv"):
        return any(KEPT & set(row) for row in csv.reader(io.StringIO(raw.decode())))
    with np.load(io.BytesIO(raw)) as z:
        return any("part" in k and {"2", "3", *KEPT} & {str(v) for v in np.unique(z[k])} for k in z.files)


def faults_in(path: str, raw: bytes, may=()) -> list[str]:
    out = [f"{path}: rows kept for a test"] if path.endswith((".csv", ".npz")) and kept_rows(path, raw) else []
    if Path(path).suffix not in TEXT:
        return out
    may_read = bool(named([path], READS))
    text = raw.decode(errors="replace")
    for words in may:
        text = text.replace(words, "")
    for i, line in enumerate(text.splitlines(), 1):
        for words in (NOWHERE, PERSONAL, *([] if may_read else [SOURCES])):
            out += [f"{path}:{i}: {w}" for w in sorted({m.group() for m in re.finditer(words, line, re.I if words != NOWHERE else 0)})]
    return out


def imports(text: str) -> set[str]:
    return set(re.findall(r"^\s*(?:from|import) (\w+)", text, re.M))


def faults(chosen: set[str], files: list[str], r: dict, read) -> list[str]:
    """What keeps the copy from being shown. `read` gives a file's bytes."""
    out = [f"{LIST}: {p} names no file" for p in [*r["in"], *r["waits"], *r["may"], *(o["file"] for o in r["open"])] if not named(files, [p])]
    out += [f"{f}: may never go" for f in sorted(chosen & named(files, r["never"]))]
    here = {Path(f).stem for f in chosen if f.endswith(".py")}
    beside = {Path(f).stem for f in files if f.startswith("experiments/") and f.endswith(".py")}
    for f in sorted(chosen):
        out += faults_in(f, read(f), r["may"].get(f, ()))
        if f.endswith(".md"):
            links = {os.path.normpath(Path(f).parent / a) for a in re.findall(r"\]\((?!\w+:|#)([^)#\s]+)", read(f).decode())}
            out += [f"{f}: links to {a}, which is not in the copy" for a in sorted(links) if named(files, [a, a + "/"]) and not named(sorted(chosen), [a, a + "/"])]
        if f.startswith("experiments/") and f.endswith(".py"):
            out += [f"{f}: imports {m}, which is not in the copy" for m in sorted((imports(read(f).decode()) & beside) - here)]
    cited = {c for f in chosen if f.startswith("paper/") and f.endswith(".md") for c in re.findall(r"experiments/[\w./-]+?\.(?:py|yaml|csv)", read(f).decode())}
    return out + [f"{c}: cited by the report, and neither goes nor waits" for c in sorted(cited - chosen - named(files, r["waits"])) if c in files]


def settled(found: list[str], r: dict) -> list[str]:
    """Faults that the list does not already hold open."""
    return [f for f in found if not any(f.startswith(o["file"] + ":") and o["fault"] in f for o in r["open"])]


def main(new: str | None = None) -> None:
    r, files = rules(), tracked()
    chosen = named(files, r["in"]) - named(files, r["waits"])
    read = lambda f: subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{f}"], capture_output=True, check=True).stdout  # noqa: E731
    bad = faults(chosen, files, r, read)
    print("\n".join(bad))
    print(f"{len(chosen)} files go, {len(files) - len(chosen)} stay, {len(named(files, r['waits']))} of them only till mended; {len(bad)} faults, {len(settled(bad, r))} of them new")
    if bad or new is None:
        sys.exit(bool(bad))
    if Path(new).exists():
        sys.exit(f"{new} is there already; give a new name")
    for f in sorted(chosen):
        to = Path(new) / f
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(read(f))
    print(f"copied to {new}")


if __name__ == "__main__":
    main(*sys.argv[1:])
