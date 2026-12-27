"""A walk through a package's code: every function, number and table that shapes a result must have a record, and every record must fit the code. Written for any package: copied
whole, never edited (docs/house-style.md of wold). It needs yaml alone."""

from __future__ import annotations

import ast
import csv
import importlib
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path

import yaml

STATUSES = ("measured", "published", "adapted", "prior")
READ = ("source", "secondhand", "unread", "none", "own", "standard", "data")
PLAIN = {0, 1, 2, 3, 4, 5, 10, 0.5, 100, 1000, 12, 1e6, 1e4, 1e-3, 1e-6, 1e-9, 1e-12}  # units, indices, halves and guards against zero


@dataclass(frozen=True)
class Book:
    """What is walked: the `modules` of `package` that hold rules; `sourced`, tables of name: (value, source) in them, as (module, table); `not_rules`, upper-case names in a module that are no
    numbers of the model, as indices, paths and copies of recorded numbers; and the file of records. `given`: such tables for values that live elsewhere, by a name of "module.table".
    `text_only`: modules read but not imported, for they need a package that may be missing. `statuses`: a package whose numbers were moved until its results looked right adds "fitted".
    `guess`: its word for a number nobody measured, which a source then starts with too. YAML reads 1e-30 as a word: write 1.0e-30."""

    package: str
    modules: tuple[str, ...]
    records_file: Path
    sourced: tuple[tuple[str, str], ...] = ()
    not_rules: dict[str, set[str]] = field(default_factory=dict)
    given: dict[str, dict[str, tuple]] = field(default_factory=dict)
    text_only: frozenset[str] = frozenset()
    statuses: tuple[str, ...] = STATUSES
    guess: str = "prior"

    def module(self, name: str):
        return importlib.import_module(f"{self.package}.{name}")

    def text(self, name: str) -> list[ast.stmt]:
        return ast.parse(Path(importlib.util.find_spec(f"{self.package}.{name}").origin).read_text()).body

    def sources(self) -> dict[str, dict[str, tuple]]:
        """Every table of name: (value, source), by "module.table"."""
        return {f"{m}.{name}": getattr(self.module(m), name) for m, name in self.sourced} | self.given

    def records(self) -> dict:
        return yaml.safe_load(Path(self.records_file).read_text())

    def functions(self) -> dict[str, set]:
        """Each function of the modelling modules, and the numbers written inside it."""
        out = {}

        def walk(body, prefix):
            for n in body:
                if isinstance(n, ast.ClassDef):
                    walk(n.body, f"{prefix}{n.name}.")
                elif isinstance(n, ast.FunctionDef):
                    out[prefix + n.name] = {c.value for c in ast.walk(n) if isinstance(c, ast.Constant) and type(c.value) in (int, float)} - PLAIN

        for m in self.modules:
            walk(self.text(m), f"{m}.")
        return out

    def module_tables(self) -> dict[str, object]:
        """Upper-case names a module defines itself."""
        out = {}
        for m in self.modules:
            mod = None if m in self.text_only else self.module(m)
            for n in self.text(m):
                for target in n.targets if isinstance(n, ast.Assign) else []:
                    for x in ast.walk(target):
                        if isinstance(x, ast.Name) and x.id.isupper() and not x.id.startswith("_") and x.id not in self.not_rules.get(m, ()):
                            out[f"{m}.{x.id}"] = getattr(mod, x.id) if mod else ast.unparse(n.value)
        return out

    def constants(self) -> list[dict]:
        rec, out = self.records()["constants"], []
        for table, values in self.sources().items():
            for k, (value, source) in values.items():
                r = rec.get(k, {})
                first = source.split(":")[0].split(" ")[0]
                status = {k: k for k in (self.guess, "measured", "fitted") if k in self.statuses}.get(self.guess if first == "chosen" else first, "published")
                read = "none" if status == self.guess else rec.get("default_read", {}).get(table, "no word on how it was read")
                out.append({"name": k, "value": value, "status": r.get("status", status), "read": r.get("read", read), "source": source})
        return out + [{"name": k, **r} for k, r in self.records()["implied"].items()]

    def missing(self) -> dict[str, list[str]]:
        """What runs without a record, records of nothing, and records that contradict the code."""
        rec, funcs = self.records(), self.functions()
        ruled = {f: k for k, r in rec["rules"].items() for f in r["code"]}
        known = {f: set() for f in funcs}
        for r in rec["rules"].values():
            for f in r["code"]:
                known.setdefault(f, set()).update(r.get("numbers", {}))
        tables = self.module_tables()
        names = {c["name"] for c in self.constants()}
        said = {k: s for t in self.sources().values() for k, (_, s) in t.items()}
        return {
            "functions with no record": sorted(
                f for f in set(funcs) - set(ruled) - set(rec["plumbing"])
                if funcs[f] or not f.rsplit(".", 1)[-1].startswith("_")
            ),
            "records of no function": sorted((set(ruled) | set(rec["plumbing"])) - set(funcs)),
            "numbers with no record": sorted(f"{f}: {n}" for f in ruled if f in funcs for n in funcs[f] - known[f]),
            "tables with no record": sorted(set(tables) - set(rec["tables"])),
            "records of no table": sorted(set(rec["tables"]) - set(tables)),
            "records of no constant": sorted(set(rec["constants"]) - names - {"default_read"}),
            "bad status": sorted(k for part in ("rules", "tables") for k, r in rec[part].items() if r.get("status") not in self.statuses or r.get("read", "none") not in READ)
            + [c["name"] for c in self.constants() if c["status"] not in self.statuses or c["read"] not in READ],
            "priors recorded as something else": sorted(c["name"] for c in self.constants() if said.get(c["name"], "").startswith(self.guess) and c["status"] != self.guess),
        }

    def unseen(self) -> dict[str, dict]:
        """What `missing` lets pass, to be looked over by eye: numbers inside plumbing, and numbers that classes hold as defaults."""
        funcs, held = self.functions(), {}
        for m in self.modules:
            for c in self.text(m):
                for n in c.body if isinstance(c, ast.ClassDef) else []:
                    if isinstance(n, ast.AnnAssign) and n.value is not None and {type(v.value) for v in ast.walk(n.value) if isinstance(v, ast.Constant) and v.value not in PLAIN} & {int, float}:
                        held[f"{m}.{c.name}.{n.target.id}"] = ast.unparse(n.value)
        return {"numbers in plumbing": {f: sorted(funcs[f]) for f in self.records()["plumbing"] if funcs.get(f)}, "class defaults": held}

    def tables(self) -> dict[str, list[dict]]:
        rec = self.records()
        rules = [{"rule": k, "equation": r["equation"], "status": r["status"], "source": r["cite"], "read": r["read"], "note": r["how"],
                  "code": ", ".join(r["code"])} for k, r in rec["rules"].items()]
        values = self.module_tables()
        lookups = [{"table": k, "what": r["what"], "status": r["status"], "source": r["cite"], "read": r.get("read", "none"),
                    "value": str(values[k]) if isinstance(values[k], (int, float, str)) and len(str(values[k])) < 20 else "in the code"} for k, r in rec["tables"].items()]
        consts = self.constants()
        count = [{"of": of, **{s: sum(r["status"] == s for r in rows) for s in self.statuses}} for of, rows in
                 (("rules", rules), ("constants", consts), ("tables", lookups))]
        return {"count": count, "rules": rules, "constants": consts, "tables": lookups}

    def write(self, out: Path, *, tables: dict | None = None) -> None:
        out.mkdir(parents=True, exist_ok=True)
        cell = lambda v: str(v).replace("|", "\\|").replace("\n", " ")  # noqa: E731
        for name, rows in (self.tables() if tables is None else tables).items():
            cols = list(rows[0])
            text = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(cell(r[c]) for c in cols) + " |" for r in rows]
            (out / f"{name}.md").write_text("\n".join(text) + "\n")
            with (out / f"{name}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, cols)
                w.writeheader()
                w.writerows(rows)
