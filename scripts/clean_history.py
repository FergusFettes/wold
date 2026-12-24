"""A copy of this repository whose history can be shown: data only as it is today, no private page, no home folder, no address but the one given. Changes nothing here and sends nothing.

uv run python scripts/clean_history.py NEW_DIR "Name <address>"     ten seconds; git-filter-repo is fetched by uvx.
Commits get new marks, and the old ones named in the logs and in the names of stores stay as written: NEW_DIR/.git/filter-repo/commit-map says which is which."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

DATA = ("checks/data/", "experiments/data/")  # of these only today's versions stay: older ones hold soil profiles under CC BY-NC and the values of sealed rows
KINDS = (".csv", ".npz")
PRIVATE = "paper/private/"  # left out whole, today's too
# Climates whose makers state no licence (sources/release.yaml): what was made with them may not be shown, and stands among open results
HELD = r"trace.?ii\b|trace-21k-ii|trace-second-run|peat-second-climate|trace'?s second run|hadcm3.raw|hadcm3's own|model's own (three |months)|raw.months|raw.air\b|raw model"
TEXT = (".py", ".yaml", ".yml", ".md", ".toml", ".json", ".jsonl", ".txt", ".sh", ".lock", ".csv")
SPEAKS = ("experiments", "paper", "checks", "drafts")  # code, registry and release list name them without a figure
HOME = r"/Users/[A-Za-z][\w.-]*|/home/[a-z][\w.-]*"


def git(at: Path, *how: str, said: bytes | None = None) -> str:
    return subprocess.run(["git", "-C", str(at), *how], input=said, capture_output=True, check=True).stdout.decode(errors="replace")


def blobs(at: Path, *of: str) -> dict[str, str]:
    """Every file ever held, by its mark: one of its paths."""
    rows = (line.split(" ", 1) for line in git(at, "rev-list", "--objects", *of).splitlines() if " " in line)
    return dict(rows)


def contents(at: Path, marks: list[str]) -> list[str]:
    raw = subprocess.run(["git", "-C", str(at), "cat-file", "--batch"], input="\n".join(marks).encode(), capture_output=True, check=True).stdout
    out, i = [], 0
    for _ in marks:
        end = raw.index(b"\n", i)
        size = int(raw[i:end].split()[2])
        out.append(raw[end + 1 : end + 1 + size].decode(errors="replace"))
        i = end + size + 2
    return out


def is_data(path: str) -> bool:
    return path.startswith(DATA) or path.endswith(KINDS) and not path.startswith("paper/")


def old_data(at: Path) -> dict[str, str]:
    today = {line.split()[2] for line in git(at, "ls-tree", "-r", "HEAD").splitlines()}
    kind = dict(line.split()[:2] for line in git(at, "cat-file", "--batch-check=%(objectname) %(objecttype)", said="\n".join(blobs(at, "HEAD")).encode()).splitlines())
    return {k: v for k, v in blobs(at, "HEAD").items() if kind[k] == "blob" and is_data(v) and k not in today}


def faults(at: Path, address: str, gone: set[str]) -> list[str]:
    """What must not be in the history of `at`, if any is."""
    held, out = blobs(at, "--all"), []
    out += [f"data of an older day: {held[k]}" for k in sorted(gone & set(held))]
    out += [f"by {who}" for who in sorted(set(git(at, "log", "--all", "--format=%ae%n%ce").split())) if who != address]
    out += ["home folder or address in a commit's words"] * bool(re.search(HOME + r"|fergus@", git(at, "log", "--all", "--format=%B")))
    home, climate, mine = re.compile(r"~|fergus@"), re.compile(HELD, re.I), Path(__file__).name
    text = {k: p for k, p in held.items() if p.endswith(TEXT) and not p.endswith(mine)}
    seen = dict(zip(text, contents(at, list(text)), strict=True))
    out += [f"home folder or address in {p}" for p in sorted({text[k] for k, v in seen.items() if home.search(v)})]
    out += [f"private: {p}" for p in sorted({p for p in held.values() if p.startswith(PRIVATE)})]
    out += [f"may hold figures from a climate with no licence: {p}" for p in sorted({p for k, p in text.items() if p.startswith(SPEAKS) and not p.endswith(".py") and climate.search(seen[k])})]
    said = [m.strip() for m in git(at, "log", "--all", "--format=%h %s%n%b%x00").split("\0")]
    return out + [f"may tell figures from a climate with no licence, a commit's words: {m.splitlines()[0]}" for m in said if climate.search(m)]


def main(new: str, who: str) -> None:
    here, new = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").strip()), Path(new)
    name, address = re.fullmatch(r"(.+) <(\S+@\S+)>", who).groups()
    if new.exists():
        sys.exit(f"{new} is there already; give a new name")
    old = old_data(here)
    people = sorted(set(git(here, "log", "--format=%an <%ae>%n%cn <%ce>").splitlines()))
    subprocess.run(["git", "clone", "-q", "--no-local", "--single-branch", "--no-tags", str(here), str(new)], check=True)
    git(new, "remote", "remove", "origin")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "blobs").write_text("\n".join(old) + "\n")
        (t / "people").write_text("".join(f"{name} <{address}> {p}\n" for p in people))
        (t / "words").write_text("regex:~\\w*==>~\n" + "".join(f"literal:{p[p.index('<') + 1 : -1]}==>{address}\n" for p in people))
        subprocess.run(["uvx", "git-filter-repo", "--force", "--quiet", "--preserve-commit-hashes", "--prune-empty", "never", "--path", PRIVATE, "--invert-paths", "--strip-blobs-with-ids", t / "blobs", "--mailmap", t / "people", "--replace-text", t / "words", "--replace-message", t / "words"], cwd=new, check=True)
    n = [int(git(r, "rev-list", "--count", "HEAD")) for r in (here, new)]
    was, now = (set(git(r, "ls-tree", "-r", "HEAD").splitlines()) for r in (here, new))
    moved = sorted(a.split("\t")[1] for a in was - now)
    print(f"{len(old)} older versions of data left out; commits {n[0]} before, {n[1]} after; of today's files {len(moved)} changed or left out: {', '.join(moved)}")
    bad = faults(new, address, set(old))
    print("\n".join(bad) if bad else "nothing found that must not be shown")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(*sys.argv[1:])
