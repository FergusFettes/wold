"""Build paper/methods.md: the chapters in order, the section shared with weald, and counts and tables from the code.

uv run python scripts/paper.py"""

from pathlib import Path

import yaml

from wold import provenance

PAPER = Path(__file__).parents[1] / "paper"


def scores(short: bool = False) -> str:
    """The table of every check at the freeze (checks/freeze.yaml); `short`: those that tell a reader what to trust."""
    rows = yaml.safe_load((PAPER.parent / "checks/freeze.yaml").read_text())
    say = {"pass": "pass", "part": "in part", "fail": "**fails**"}
    if short:
        rows = sorted((r for r in rows.values() if r.get("trust")), key=lambda r: r["verdict"] != "pass")
        verdict = lambda r: r["warn"] if "warn" in r else "still holds, read before" if r["verdict"] == "pass" and r["seen"] else say[r["verdict"]]  # noqa: E731
        return "\n".join(["| What wold says | Score | Asked | Simplest rule | |", "|---|---|---|---|---|", *(f"| {r['what']} | {r['score']} | {r['mark']} | {'' if r['simplest'] is None else r['simplest']} | {verdict(r)} |" for r in rows)])
    head = ["| | Check | Score | Asked | Simplest rule | Places | Looks before | Changed after a look | Verdict |", "|---|---|---|---|---|---|---|---|---|"]
    blank = lambda v: "" if v is None else v  # noqa: E731
    return "\n".join(head + [f"| {k} | {r['what']} | {r['score']} | {r['mark']} | {blank(r['simplest'])} | {blank(r['n'])} | {blank(r['seen'])} | {blank(r.get('after'))} | {say[r['verdict']]} |" for k, r in rows.items()])


def build() -> str:
    shared = (PAPER / "boundary.md").read_text().split("\n", 1)[1].strip().replace("(a gap)", "(`GAP 14`)")
    return "\n".join(p.read_text() for p in sorted((PAPER / "chapters").glob("*.md"))).replace("{{boundary}}", shared).replace("{{count}}", (PAPER / "tables" / "count.md").read_text().strip()).replace("{{scores}}", scores()).replace("{{trust}}", scores(short=True))


if __name__ == "__main__":
    provenance.write(PAPER / "tables")
    (PAPER / "methods.md").write_text(build())
