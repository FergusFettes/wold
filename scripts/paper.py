"""Build paper/methods.md: the chapters in order, the section shared with weald, and counts and tables from the code.

uv run python scripts/paper.py"""

import csv
import re
import runpy
import sys
import unicodedata
from pathlib import Path

import yaml

from wold import provenance
from wold.sources import load_registry

PAPER = Path(__file__).parents[1] / "paper"


# The frozen record keeps its own words. In the printed tables these are put plainly; each must still be found there (tests/test_provenance.py)
PLAIN = {
    "0.78 m out in the middle": "median error 0.78 m",
    "0.66 m by the evened beds that cuts use": "0.66 m with the smoothed river beds that stores use",
    "1.65 times out in the middle": "median error a factor of 1.65",
    "1.19 times out in the middle": "median error a factor of 1.19",
    "1.51 times out": "wrong by a factor of 1.51",
    "as wold tells it from": "as wold judges it from",
    "finds 32 %; 83 % of those named are right": "finds 32 % of mapped peat; 83 % of what it calls peat is correct",
    "the river map that wold is steered by": "the river map that wold's routing follows",
    "Mapped rivers steer the routing, so this tests following and not finding": "The routing follows the mapped rivers, so this does not test whether wold could find rivers by itself",
    "after a first 32 %": "after a first score of 32 %",
    "after a first 39 %": "after a first score of 39 %",
    "10 points over": "10 percentage points over",
    "by luck": "by chance",
    "14 with 10 km of land counted round the box": "or 14 when 10 km of land around the box is included",
}


def plain(text: str) -> str:
    for frozen, said in PLAIN.items():
        text = text.replace(frozen, said)
    return text


def scores(short: bool = False) -> str:
    """The table of every check at the freeze (checks/freeze.yaml); `short`: those that tell a reader what to trust."""
    rows = yaml.safe_load((PAPER.parent / "checks/freeze.yaml").read_text())
    say = {"pass": "pass", "part": "in part", "fail": "**fails**"}
    if short:
        rows = sorted((r for r in rows.values() if r.get("trust")), key=lambda r: r["verdict"] != "pass")
        verdict = lambda r: r["warn"] if "warn" in r else "still holds, read before" if r["verdict"] == "pass" and r["seen"] else say[r["verdict"]]  # noqa: E731
        return plain("\n".join(["| What wold says | Judged by | Score | Asked | Simplest rule | Verdict |", "|---|---|---|---|---|---|", *(f"| {r['what']} | {r['by']} | {r['score']} | {r['mark']} | {'' if r['simplest'] is None else r['simplest']} | {verdict(r)} |" for r in rows)]))
    head = ["| | Check | Judged by | Score | Asked | Simplest rule | Places | Times scored before | Changed after a scoring | Verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    blank = lambda v: "" if v is None else v  # noqa: E731
    return plain("\n".join(head + [f"| {k} | {r['what']} | {r['by']} | {r['score']} | {r['mark']} | {blank(r['simplest'])} | {blank(r['n'])} | {blank(r['seen'])} | {blank(r.get('after'))} | {say[r['verdict']]} |" for k, r in rows.items()]))


PART_OF = (("4, the maps", ("habitat", "cut", "split", "grid", "card", "gates", "rivers", "rivernet", "sources")), ("5, water", ("physics.hillslope", "engine.core", "engine.water", "engine.site", "engine.storage", "engine.held", "engine.gley", "engine.squares", "engine.stream", "engine.flood", "engine.params", "rooting")),
           ("6, weather and storms", ("engine.weather", "engine.days", "engine.storm", "sources.records")), ("7, acidity and nitrogen", ("engine.chemistry", "engine.params.CHEM")), ("8, through time", ("history",)), ("9, under a forest", ("exchange", "finer", "settings")))
NOT_HERE = {"bgs_sdtm", "hutton_soils250k", "soilgrids2017_depth", "chelsa_trace21k", "chelsa_trace21k_centuries", "trace21k_ii", "bridge_hadcm3", "emodnet_geology"}  # read by wold for something no figure of the report rests on


def _table(head: list[str], rows: list[list]) -> str:
    cell = lambda v: str("" if v is None else v).replace("|", "\\|").replace("\n", " ").strip()  # noqa: E731
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(cell, r)) + " |" for r in rows)])


def assumed(t: dict) -> str:
    """How many rules and numbers of each chapter are assumed. A module belongs to the chapter with the longest name that begins it."""
    chapter = lambda code: max(((len(m), name) for name, of in PART_OF for m in of if code == m or code.startswith(m + ".")))[1]  # noqa: E731
    home = {k: f"{module}.{table}" for (module, table) in provenance.SOURCED for k in provenance.BOOK.sources()[f"{module}.{table}"]}
    code = [(r["code"].split(", ")[0], r["status"]) for r in t["rules"]] + [(home.get(r["name"], "habitat"), r["status"]) for r in t["constants"]] + [(r["table"], r["status"]) for r in t["tables"]]
    said = [(chapter(c), s) for c, s in code]
    names = [name for name, _ in PART_OF]
    rows = [[n, len(of := [s for c, s in said if c == n]), of.count("prior"), f"{100 * of.count('prior') / len(of):.0f} %"] for n in names]
    n, k = len(said), sum(s == "prior" for _, s in said)
    return _table(["Chapter", "Rules, numbers and tables", "Assumed", "Share"], [*rows, ["all", n, k, f"{100 * k / n:.0f} %"]])


def gaps() -> str:
    return "\n".join(v for v in (PAPER / "gaps.md").read_text().split("\n") if v.startswith("|"))


NO_TERMS = {"trace21k_ii", "bridge_hadcm3"}  # their makers state no terms, so the report does not name them
UNSTATED = ("climate of each century by the second model run again", "climate of each thousand years by HadCM3's own months")  # their makers state no terms
UNSTATED_NUMBERS = {f"history.climate.{k}" for k in ("TRACE_II", "BRIDGE", "BRIDGE_SETS", "LEVEL_M", "CELL_M")}


def report_tables() -> dict:
    """The provenance rows used by both the report and its public CSVs."""
    tables = provenance.tables()
    tables["rules"] = [r for r in tables["rules"] if r["rule"] not in UNSTATED]
    tables["tables"] = [r for r in tables["tables"] if r["table"] not in UNSTATED_NUMBERS]
    for count in tables["count"]:
        for status in provenance.STATUSES:
            count[status] = sum(r["status"] == status for r in tables[count["of"]])
    return tables


def rules(t: dict) -> str:
    return "Readers for two climates whose makers state no terms are in the code and are not described here.\n\n" + "\n\n".join(f"**{r['rule']}** ({r['status']}; read: {r['read']}). `{r['equation']}`" + (f" *Source:* {r['source']}." if r["source"] else "") + (f" {r['note']}." if r["note"] else "") for r in t["rules"])


def numbers(t: dict) -> str:
    one = _table(["Name", "Value", "Mark", "Read", "What it is, and its source"], [[r["name"], r["value"], r["status"], r["read"], r["source"]] for r in t["constants"]])
    return one + "\n\nLookup tables and single numbers in the modules:\n\n" + _table(["Name", "Value", "Mark", "Read", "What it is", "Source"], [[r["table"], r["value"], r["status"], r["read"], r["what"], r["source"]] for r in t["tables"]])


def data() -> str:
    """Every data source with its licence and credit, and what the checks are scored on."""
    reg = load_registry()
    used = _table(["Name", "What", "Licence", "Credit"], [[k, v["title"], v["licence"]["name"], v["licence"]["attribution"]] for k, v in reg.items() if k not in NOT_HERE])
    sys.path.insert(0, str(PAPER.parent / "checks"))
    checks = [runpy.run_path(str(p))["CHECK"] for p in sorted((PAPER.parent / "checks").glob("c[0-9]*_*.py"))]
    score = _table(["Check", "Scored on"], [[c["id"], c["licence"]] for c in checks if c["licence"] != "none needed"])
    quoted = _table(*(lambda r: (r[0], r[1:]))(list(csv.reader((PAPER / "evidence.csv").open()))))
    return f"{used}\n\nWhat the checks are scored on. None of it goes into a store.\n\n{score}\n\nWhat else the text holds the model against.\n\n{quoted}\n\nwold can also read these, and nothing in this report rests on them: {', '.join(sorted(reg[k]['title'] for k in NOT_HERE - {"hutton_soils250k", *NO_TERMS} if k in reg))}. The code also holds readers for two climates whose makers state no terms; they are not described here."


def works() -> list[dict]:
    """The rows of references.csv, by the name each work goes by, accents and case aside."""
    plain = lambda r: unicodedata.normalize("NFKD", r["cited_as"]).encode("ascii", "ignore").decode().casefold()  # noqa: E731
    return sorted(csv.DictReader((PAPER / "references.csv").open()), key=plain)


def references() -> str:
    """Every work named, from references.csv."""
    out = []
    for r in works():
        v = {k: "" if x in ("not confirmed", "none given") else x.strip() for k, x in r.items()}
        where = " ".join(x for x in (v["journal_or_publisher"], v["volume"]) if x) + (f", {v['pages']}" if v["pages"] else "")
        link = f"https://doi.org/{v['doi_or_address']}" if v["doi_or_address"].startswith("10.") else v["doi_or_address"]
        unsure = "details not confirmed" if "not confirmed" in r.values() else ""
        parts = [f"**{v['cited_as']}**", v["authors"] + (f" ({v['year']})" if v["year"] else ""), v["title"], where, link, f"*Read:* {v['how_read']}" + (f"; {unsure}" if unsure else "")]
        out.append("- " + ". ".join(x.rstrip(".") for x in parts if x) + ".")
    return "\n".join(out)


HERE = "*Code and data availability*"


def standalone(text: str) -> str:
    """The main report by itself: what it says of parts that only the methods supplement holds must say so, and no link may lead to a file beside it."""
    text = text.replace("[gaps.md](gaps.md)", "the gap register of the methods supplement")
    text = re.sub(r"\[([^\]]+)\]\([\w./-]+\.md\)", r"\1", text)
    text = text.replace("a list of known holes, given at the end of chapter 12", "a list of known holes, the gap register of the methods supplement")
    text = re.sub(r"\b[Aa]ppendix D\b", HERE, text)
    text = re.sub(r"\bAppendices A and B\b", "Appendices A and B of the methods supplement", text)
    text = re.sub(r"\bAppendix ([ABCE])\b", r"Appendix \1 of the methods supplement", text)
    held = set(re.findall(r"^#+ (\d+\.\d+(?:\.\d+)?)", text, re.M))
    away = lambda m: m[0] if m[2] in held else f"{m[1]}methods supplement, section {m[2]}{m[3]}"  # noqa: E731
    return re.sub(r"(\()(?:section )?((?:[1-9]|1[0-4])\.\d{1,2}(?:\.\d)?)(\))", away, text)


def build(tables: dict | None = None, *, main: bool = False) -> str:
    tables = report_tables() if tables is None else tables
    shared = (PAPER / "boundary.md").read_text().split("\n", 1)[1].strip().replace("(a gap)", "(`GAP 14`)")
    chapters = sorted((PAPER / "chapters").glob("*.md"))
    text = "\n".join(p.read_text().replace("](../", "](") for p in chapters if not main or not p.name.startswith("80-"))
    if main:
        text = re.sub(r"<!-- supplement-only -->.*?<!-- end-supplement-only -->", "", text, flags=re.DOTALL)
        appendix = next(p.read_text() for p in chapters if p.name.startswith("80-"))
        availability = appendix.split("## Appendix D. Versions, inputs and reproduction\n", 1)[1].split("## Appendix E.", 1)[0]
        text = text.replace("## References", "## Code and data availability\n" + availability + "## References", 1)
    count = _table(list(tables["count"][0]), [list(row.values()) for row in tables["count"]])
    parts = {"boundary": shared, "count": count, "scores": scores(), "trust": scores(short=True),
             "assumed": assumed(tables), "gaps": gaps(), "references": references()}
    if main:
        parts["scores"] = "The full score table, including sample sizes and how often each check had been scored before, is in the methods supplement."
        parts["gaps"] = "The numbered gap register is in the methods supplement."
    else:
        parts.update(rules=rules(tables), numbers=numbers(tables), data=data())
    for name, part in parts.items():
        text = text.replace("{{" + name + "}}", part)
    return standalone(text) if main else text


if __name__ == "__main__":
    tables = report_tables()
    provenance.write(PAPER / "tables", tables=tables)
    (PAPER / "methods.md").write_text(build(tables))
