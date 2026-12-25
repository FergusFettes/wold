"""Scorecards: every check in one folder, run and printed. How to write one: checks/README.md of wold. Written for any package: copied whole, never edited (docs/house-style.md of wold).
It needs yaml alone. A file about.yaml beside the checks may say whom they serve (`serves`, a letter and a name each) and what opens raw files (`raw`, module:function)."""

from __future__ import annotations

import datetime
import hashlib
import importlib
import importlib.util
import json
import multiprocessing
import resource
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

PACKAGE = Path(__file__).parent.name
KINDS = ("open", "split", "spent", "look")
PARTS = ("build", "test", "sealed")
FEW = 30  # under this many places, half build and half test, with none sealed
LEVELS = ("quick", "standard", "full")
SET_ASIDE = ("parked", "void")  # said in cards.yaml with the reason; such a check needs no file, and is not run if it has one
NEEDED = {"id", "mark", "data", "licence", "kind", "expected", "levels", "minutes"}
SAME = 0.01  # a value within this share of the last one has not changed


def about(root: Path) -> dict:
    p = Path(root) / "about.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def _mark(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:12]


class Data:
    """What a check may read: small files in checks/data, and raw files if the package has a way to open them, which must keep `used`, {source: {file: {"sha256": ...}}}. Everything
    read is recorded by its hash."""

    def __init__(self, folder: Path, part: str = ""):
        self.folder, self.part, self.raw, self.files = Path(folder), part, None, {}
        if opener := about(self.folder.parent).get("raw"):
            module, _, name = opener.partition(":")
            self.raw = getattr(importlib.import_module(module), name)()

    def file(self, name: str) -> Path:
        p = self.folder / name
        if not p.exists():
            raise FileNotFoundError(f"checks/data/{name}")
        self.files[name] = _mark(p)
        return p

    def used(self) -> dict[str, str]:
        return self.files | {f: v["sha256"][:12] for s in (self.raw.used.values() if self.raw else ()) for f, v in s.items()}


def deal(places, seed: str) -> dict[str, str]:
    """Which part each place belongs to, by a fixed shuffle of whole places: 45 % build, 45 % test, 10 % sealed. Call it on
    names alone, before any value is read, and keep the answer beside the data."""
    names = sorted(set(map(str, places)), key=lambda p: hashlib.sha256(f"{seed}|{p}".encode()).digest())
    sealed = round(0.1 * len(names)) if len(names) >= FEW else 0
    build = (len(names) - sealed + 1) // 2
    return {p: "build" if k < build else "sealed" if k >= len(names) - sealed else "test" for k, p in enumerate(names)}


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    if str(path.parent) not in sys.path:  # checks may share helpers
        sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(m)
    c = m.CHECK
    if miss := NEEDED - c.keys():
        raise ValueError(f"{path.name}: CHECK lacks {', '.join(sorted(miss))}")
    if c["kind"] not in KINDS or not c["levels"] or set(c["levels"]) - set(LEVELS):
        raise ValueError(f"{path.name}: kind is one of {KINDS}, levels are from {LEVELS}")
    if (c["kind"] == "split") != ("parts" in c) or set(c.get("parts", ())) - set(PARTS):
        raise ValueError(f"{path.name}: a split check, and no other, names its parts, from {PARTS}")
    return m


def _run(path: Path, level: str, folder: Path, part: str) -> dict:
    """One check at one level on one part of its places, in its own process, so its time and memory are its own and a crash stops nothing else."""
    t = time.perf_counter()
    try:
        data = Data(folder, part)
        out = json.loads(json.dumps(load(path).run(level, data), default=lambda v: v.item()))  # numpy numbers to plain ones
        out["state"] = state(out)
        out["read"] = data.used()
    except FileNotFoundError as e:
        out = {"state": "NOT RUN", "note": f"missing: {e}"}
    except Exception as e:
        out = {"state": "BROKEN", "note": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return out | {"level": level, "part": part, "seconds": round(time.perf_counter() - t, 2), "peak_mb": round(peak / (1e6 if sys.platform == "darwin" else 1e3))}


def state(out: dict) -> str:
    """PASS needs the mark met and the simplest rule beaten. `passed` None: reported, never judged."""
    if out.get("passed") is None:
        return "REPORT"
    if not out["passed"]:
        return "FAIL"
    b = out.get("baseline")
    beaten = b is None or (out["value"] > b if out.get("better") == "higher" else out["value"] < b)
    return "PASS" if beaten and not out.get("partial") else "PART"


def change(new: dict, old: dict | None) -> str:
    """Better, worse or nothing, against the last committed result."""
    if old is None or "value" not in new or "value" not in old:
        return "" if old is None or new["state"] == old["state"] else f"was {old['state']}"
    a, b = new["value"], old["value"]
    if abs(a - b) <= SAME * max(abs(a), abs(b)) or new.get("passed") is None:
        return "" if new["state"] == old["state"] else f"was {old['state']}"
    return f"{'better' if (a > b) == (new.get('better') == 'higher') else 'WORSE'}, was {b:.3g}"


def _git(root: Path, *a) -> str | None:
    r = subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def results(root: Path, i: str, committed: bool = False) -> list[dict]:
    p = root / "results" / f"{i}.jsonl"
    text = _git(root, "show", f"HEAD:./results/{i}.jsonl") if committed else p.read_text() if p.exists() else None
    return [json.loads(ln) for ln in (text or "").splitlines()]


def last(root: Path, i: str, level: str, part: str, committed: bool = False) -> dict | None:
    return next((r for r in reversed(results(root, i, committed)) if (r["level"], r["part"]) == (level, part)), None)


def keep(root: Path, i: str, r: dict) -> None:
    """Add a result to its file, never changing those before it. A result that says the same as the last is not added."""
    tell = lambda x: {k: v for k, v in x.items() if k not in ("date", PACKAGE, "seconds", "peak_mb")}  # noqa: E731
    was = last(root, i, r["level"], r["part"])
    if was is None or tell(was) != json.loads(json.dumps(tell(r))):
        _add(root / "results" / f"{i}.jsonl", json.dumps(r))


def _add(p: Path, line: str) -> None:
    p.parent.mkdir(exist_ok=True)
    with open(p, "a") as f:
        f.write(line + "\n")


def look(root: Path, i: str, part: str, code: str) -> int:
    """Count how often a part has been scored by different code. Returns the count, this one included."""
    p = root / "results" / "looks.txt"
    seen = {tuple(ln.split()[:3]) for ln in p.read_text().splitlines()} if p.exists() else set()
    if (i, part, code) not in seen:
        _add(p, f"{i} {part} {code} {datetime.date.today().isoformat()}")
        seen.add((i, part, code))
    return sum(s[:2] == (i, part) for s in seen)


def _code(*paths: Path) -> str:
    """One mark for all the code that made a score."""
    h = hashlib.sha256()
    for p in sorted(q for path in paths for q in (path.rglob("*") if path.is_dir() else [path])):
        if p.suffix in (".py", ".yaml"):
            h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:10]


def cards(root: Path, only: list[str] = (), slow: bool = False, save: bool = True, release: bool = False, build: bool = False) -> int:
    listed = yaml.safe_load((root / "cards.yaml").read_text())
    found, jobs, out = {}, [], {}
    for p in sorted(root.glob("c*_*.py")):
        try:
            m = load(p)
        except Exception as e:
            out[".".join(p.stem[1:].split("_")[:2]), "", ""] = {"state": "BROKEN", "note": f"{p.name}: {type(e).__name__}: {e}"}
            continue
        i = m.CHECK["id"]
        if i in found:
            raise SystemExit(f"{PACKAGE}: two files for check {i}")
        found[i] = (p, m.CHECK)
    known = {i for c in listed.values() for i in c["checks"]}
    if odd := set(found) - known:
        raise SystemExit(f"{PACKAGE}: not in cards.yaml: {', '.join(sorted(odd))}")
    want = lambda i: not only or any(i == o or i.split(".")[0] == o for o in only)  # noqa: E731
    aside = {i: (k, c[k]) for card in listed.values() for i, c in card["checks"].items() for k in SET_ASIDE if c.get(k)}
    for i, (k, why) in aside.items():
        if want(i):
            out[i, "", ""] = {"state": k.upper(), "note": why}
    for i, (p, c) in ((i, f) for i, f in found.items() if i not in aside):
        for level, part in ((lv, pt) for lv in c["levels"] for pt in c.get("parts", ("",)) if want(i)):
            if build and part not in ("", "build"):
                out[i, level, part] = {"state": "SHUT", "note": "only build halves were asked for"}
            elif part == "sealed" and not release:
                out[i, level, part] = {"state": "SHUT", "note": "sealed: opened for a release, with --release"}
            elif part == "sealed" and _git(root, "status", "--porcelain", "--", p.name) != "":
                out[i, level, part] = {"state": "SHUT", "note": f"commit {p.name} with its expected result first"}
            elif c["minutes"] > 1 and not slow:
                r = last(root, i, level, part)
                out[i, level, part] = r | {"old": True} if r else {"state": "NOT RUN", "note": f"takes {c['minutes']} minutes: use --slow"}
            else:
                jobs.append((i, p, level, part))
    commit = (_git(root, "rev-parse", "--short", "HEAD") or "").strip() + ("+" if _git(root, "status", "--porcelain", "--", "../src") else "")
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as ex:
        for (i, p, level, part), f in [(j, ex.submit(_run, j[1], j[2], root / "data", j[3])) for j in jobs]:
            r = f.result()
            trace = r.pop("trace", None)
            if trace and only:
                print(trace, file=sys.stderr)
            if r["state"] not in ("NOT RUN", "BROKEN"):
                if save:
                    keep(root, i, r | {"date": datetime.date.today().isoformat(), PACKAGE: commit})
                if part in ("test", "sealed"):  # counted even when nothing else is saved
                    r["looks"] = look(root, i, part, _code(Path(__file__).parent, p))
            out[i, level, part] = r
    show(root, listed, found, out, want)
    return 1 if any(r["state"] == "BROKEN" for r in out.values()) else 0


def show(root: Path, listed: dict, found: dict, out: dict, want) -> None:
    serves = about(root).get("serves") or {t: t for card in listed.values() for c in card["checks"].values() for t in c["for"]}
    tally = {t: {} for t in serves}
    moved = []
    rank = lambda k: ((*LEVELS, "").index(k[1]), ("", *PARTS).index(k[2]))  # noqa: E731
    for n, card in listed.items():
        rows = []
        for i, c in card["checks"].items():
            mine = sorted((k for k in out if k[0] == i), key=rank)
            told = [k for k in mine if k[2] in ("", "test")]  # the build part never speaks for a check
            for t in c["for"] if want(i) and "where" not in c else "":
                s = out[told[-1]]["state"] if told else "NONE"
                tally[t][s] = tally[t].get(s, 0) + 1
            for k in mine:
                r = out[k]
                step = "" if r.get("old") else change(r, last(root, *k, committed=True))
                if step:
                    moved.append(f"{' '.join(filter(None, k))}: {r['state']}, {step}")
                notes = [f"{r['value']:.3g} {r.get('unit', '')}" if "value" in r else "",
                         f"(simplest rule {r['baseline']:.3g})" if r.get("baseline") is not None else "",
                         found[i][1]["mark"] if i in found and r["state"] in ("PASS", "PART", "FAIL") else "",
                         f"looked at {r['looks']} times" if r.get("looks", 1) > 1 else "", r.get("note", ""),
                         f"run {r['date']}" if r.get("old") else f"{r['seconds']:.0f} s, {r['peak_mb']} MB" if "seconds" in r else ""]
                rows.append(f"  {i:5s} {r['state']:8s} {c['title'][:52]:52s} {' '.join(filter(None, k[1:])):14s} " + "; ".join(x for x in notes if x))
            if want(i) and "where" in c and not mine:
                rows.append(f"  {i:5s} {'-':8s} {c['title'][:52]:52s} scored in {c['where']}")
        rest = [i for i, c in card["checks"].items() if want(i) and "where" not in c and not any(k[0] == i for k in out)]
        if rows or rest:
            print("\n".join([f"\n{n}. {card['title']}", *rows, *([f"  no check yet: {', '.join(rest)}"] if rest else [])]))
    print("\nWho it serves")
    for t, name in serves.items():
        print(f"  {name:18s} " + (", ".join(f"{k} {v}" for k, v in sorted(tally[t].items())) or "nothing asked"))
    print("\nSince the last commit: " + ("; ".join(moved) or "nothing changed"))
