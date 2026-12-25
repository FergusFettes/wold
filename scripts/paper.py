"""Build paper/methods.md: the chapters in order, the section shared with weald, and counts and tables from the code.

uv run python scripts/paper.py"""

from pathlib import Path

from wold import provenance

PAPER = Path(__file__).parents[1] / "paper"


def build() -> str:
    shared = (PAPER / "boundary.md").read_text().split("\n", 1)[1].strip().replace("(a gap)", "(`GAP 14`)")
    return "\n".join(p.read_text() for p in sorted((PAPER / "chapters").glob("*.md"))).replace("{{boundary}}", shared).replace("{{count}}", (PAPER / "tables" / "count.md").read_text().strip())


if __name__ == "__main__":
    provenance.write(PAPER / "tables")
    (PAPER / "methods.md").write_text(build())
