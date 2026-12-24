"""Tables of every rule and number, joined to the live code: `wold provenance`. `missing` lists what has no record."""

from __future__ import annotations

import ast
import csv
import importlib
from importlib import resources
from pathlib import Path

import yaml

STATUSES = ("measured", "published", "adapted", "prior")
READ = ("source", "secondhand", "unread", "none")
MODULES = ("habitat", "engine.core", "engine.water", "engine.weather", "engine.storage", "engine.chemistry", "engine.site", "engine.storm", "engine.flood", "engine.params",
           "sources.ground", "sources.climate", "sources.records", "rivers", "gates", "rooting", "history.guard", "history.climate", "history.start", "history.peat", "history.sea", "history.grown", "history.coast", "history.drowned", "exchange", "rivernet", "settings")
SOURCED = (("habitat", "PARAMS"), ("engine.params", "P"), ("engine.params", "CHEM"), ("rivers", "PARAMS"), ("gates", "PARAMS"))  # (value, source) by name in each
# Names, indices, paths and copies of recorded numbers.
NOT_RULES = {
    "habitat": {"PARAMS", "P", "NAMES", "WATER", "BANK", "FLOODPLAIN", "FLOOR", "LOWER", "MID", "UPPER", "STEEP", "PRESETS", "HEIGHTS", "BEDS", "FOLLOW", "NODATA"},
    "engine.core": {"SOIL", "TABLE", "BANK", "FEEDBACK", "STORES", "INPUTS", "FLUXES", "GROUND"},
    "engine.water": {"CW", "T_SNOW", "T_RAIN", "EASY", "MELT_RULES", "SNOW_RULES"},
    "history.drowned": {"BORROWED"},
    "rivernet": {"PIXEL_M", "ACROSS", "NORTH"},
    "engine.weather": {"ADDED"}, "engine.storage": {"STRUCTURE"}, "engine.site": {"TEXTURE_RULES", "PEAT_RULES"},
    "engine.params": {"P", "VALUE", "CHEM"},
    "engine.chemistry": {"LAYERS", "STORES", "FLUXES", "LOW", "HIGH"},
    "sources.ground": {"SPMM", "SPMM_URL", "HUTTON", "HUTTON_URL", "SOIL_TEXTURE", "SOIL", "TILE_M", "VMD", "RIVERS", "RIVERS_URL", "NAMES", "NAMES_URL", "HYDROLAKES", "WATER", "WATER_NEEDS", "BEDROCK", "SUPERFICIAL",
                       "SUBSTRATE", "SDTM", "BDTICM", "DEPTH", "D8", "STEPS"},
    "sources.records": {"TERRACLIMATE", "VARIABLES", "FIRST_YEAR"},
    "rivers": {"PARAMS", "P", "BRITAIN"}, "gates": {"PARAMS", "P", "STEPS"},
    "history.peat": {"RULES"}, "history.guard": {"BRITAIN"}, "history.climate": {"STEP", "DATA"}, "history.sea": {"DATA"}, "history.coast": {"FLOOR"}, "history.start": {"LINES_ACROSS", "LINES_M"},
    "sources.climate": {"HADUK", "CHELSA", "DAYS", "MID_MONTH", "CLIMATE", "PERIOD"},
}
PLAIN = {0, 1, 2, 3, 4, 5, 10, 0.5, 100, 1000, 12, 1e6, 1e4, 1e-3, 1e-6, 1e-9, 1e-12}  # units, indices, halves and guards against zero


def records() -> dict:
    return yaml.safe_load((resources.files("wold.provenance") / "records.yaml").read_text())


def functions() -> dict[str, set]:
    """Each function of the modelling modules, and the numbers written inside it."""
    out = {}

    def walk(body, prefix):
        for n in body:
            if isinstance(n, ast.ClassDef):
                walk(n.body, f"{prefix}{n.name}.")
            elif isinstance(n, ast.FunctionDef):
                out[prefix + n.name] = {c.value for c in ast.walk(n) if isinstance(c, ast.Constant) and type(c.value) in (int, float)} - PLAIN

    for m in MODULES:
        walk(ast.parse(Path(importlib.import_module(f"wold.{m}").__file__).read_text()).body, f"{m}.")
    return out


def module_tables() -> dict[str, object]:
    """Upper-case names a module defines itself."""
    out = {}
    for m in MODULES:
        mod = importlib.import_module(f"wold.{m}")
        tree = ast.parse(Path(mod.__file__).read_text()).body
        for n in tree:
            for target in n.targets if isinstance(n, ast.Assign) else []:
                for x in ast.walk(target):
                    if isinstance(x, ast.Name) and x.id.isupper() and not x.id.startswith("_") and x.id not in NOT_RULES.get(m, ()):
                        out[f"{m}.{x.id}"] = getattr(mod, x.id)
    return out


def constants() -> list[dict]:
    rec, out = records()["constants"], []
    for m, name in SOURCED:
        for k, (value, source) in getattr(importlib.import_module(f"wold.{m}"), name).items():
            r = rec.get(k, {})
            first = source.split(":")[0].split(" ")[0]
            status = {"prior": "prior", "chosen": "prior", "measured": "measured"}.get(first, "published")
            read = "none" if status == "prior" else rec["default_read"][f"{m}.{name}"]
            out.append({"name": k, "value": value, "status": r.get("status", status), "read": r.get("read", read), "source": source})
    return out + [{"name": k, **r} for k, r in records()["implied"].items()]


def missing() -> dict[str, list[str]]:
    """What runs without a record, records of nothing, and records that contradict the code."""
    rec, funcs = records(), functions()
    ruled = {f: k for k, r in rec["rules"].items() for f in r["code"]}
    known = {f: set() for f in funcs}
    for r in rec["rules"].values():
        for f in r["code"]:
            known.setdefault(f, set()).update(r.get("numbers", {}))
    tables = module_tables()
    names = {c["name"] for c in constants()}
    said = {k: s for m, t in SOURCED for k, (_, s) in getattr(importlib.import_module(f"wold.{m}"), t).items()}
    return {
        "functions with no record": sorted(set(funcs) - set(ruled) - set(rec["plumbing"])),
        "records of no function": sorted((set(ruled) | set(rec["plumbing"])) - set(funcs)),
        "numbers with no record": sorted(f"{f}: {n}" for f in ruled if f in funcs for n in funcs[f] - known[f]),
        "tables with no record": sorted(set(tables) - set(rec["tables"])),
        "records of no table": sorted(set(rec["tables"]) - set(tables)),
        "records of no constant": sorted(set(rec["constants"]) - names - {"default_read"}),
        "bad status": sorted(k for part in ("rules", "tables") for k, r in rec[part].items() if r.get("status") not in STATUSES or r.get("read", "none") not in READ)
        + [c["name"] for c in constants() if c["status"] not in STATUSES or c["read"] not in READ],
        "priors recorded as something else": sorted(c["name"] for c in constants() if said.get(c["name"], "").startswith("prior") and c["status"] != "prior"),
    }


def tables() -> dict[str, list[dict]]:
    rec = records()
    rules = [{"rule": k, "equation": r["equation"], "status": r["status"], "source": r["cite"], "read": r["read"], "note": r["how"],
              "code": ", ".join(r["code"])} for k, r in rec["rules"].items()]
    values = module_tables()
    lookups = [{"table": k, "what": r["what"], "status": r["status"], "source": r["cite"],
                "value": str(values[k]) if isinstance(values[k], (int, float, str)) and len(str(values[k])) < 20 else "in the code"} for k, r in rec["tables"].items()]
    consts = constants()
    count = [{"of": of, **{s: sum(r["status"] == s for r in rows) for s in STATUSES}} for of, rows in
             (("rules", rules), ("constants", consts), ("tables", lookups))]
    return {"count": count, "rules": rules, "constants": consts, "tables": lookups}


def write(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cell = lambda v: str(v).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    for name, rows in tables().items():
        cols = list(rows[0])
        text = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(cell(r[c]) for c in cols) + " |" for r in rows]
        (out / f"{name}.md").write_text("\n".join(text) + "\n")
        with (out / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(rows)
