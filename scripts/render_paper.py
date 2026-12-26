"""Render the report PDF, bibliography and methods supplement from the public sources."""

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from paper import PAPER, build

ROOT = PAPER.parent


def author(name: str) -> dict:
    family, comma, given = name.strip().partition(",")
    return {"family": family, "given": given.strip()} if comma else {"literal": family}


def bibliography() -> str:
    entries = []
    with (PAPER / "references.csv").open() as f:
        for row in csv.DictReader(f):
            known = {k: v.strip() for k, v in row.items() if v.strip() not in ("", "none given", "not confirmed")}
            address = known.get("doi_or_address", "")
            volume = known.get("volume")
            entry = {"id": re.sub(r"[^a-zA-Z0-9]+", "-", row["cited_as"]).strip("-"),
                     "type": "article-journal" if volume else "document",
                     "title": known.get("title", row["cited_as"])}
            for key, value in (("volume", volume), ("page", known.get("pages")),
                               ("container-title" if volume else "publisher", known.get("journal_or_publisher"))):
                if value:
                    entry[key] = value
            if known.get("authors"):
                entry["author"] = [author(name) for name in known["authors"].split(";")]
            if known.get("year", "").isdigit():
                entry["issued"] = {"date-parts": [[int(known["year"])]]}
            if address:
                entry["DOI" if address.startswith("10.") else "URL"] = address
            entries.append(entry)
    return subprocess.run(["pandoc", "-f", "csljson", "-t", "bibtex"], input=json.dumps(entries),
                          text=True, capture_output=True, check=True).stdout


def render(out: Path) -> None:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    references = bibliography()
    full = build()
    _, heading, appendices = full.partition("## Appendix A.")
    with TemporaryDirectory(prefix=".wold-paper-", dir=out) as directory:
        temp = Path(directory)
        main = build(main=True)
        # The title page metadata supplies the title and byline in the PDF.
        main = main[main.index("### Abstract"):].replace("### Abstract", "## Abstract", 1)
        source = temp / "main.md"
        source.write_text(main)
        style = temp / "style.tex"
        style.write_text(
            r"\usepackage{xurl,fvextra}" "\n"
            r"\fvset{breaklines,breakanywhere}" "\n"
            r"\setlength{\emergencystretch}{3em}" "\n"
        )
        pdf = temp / "wold-methods.pdf"
        subprocess.run(
            ["pandoc", str(source), "--from=markdown-implicit_figures+lists_without_preceding_blankline+autolink_bare_uris",
             "--resource-path", str(PAPER), "--pdf-engine=xelatex", "--toc",
             "--toc-depth=2", "-M", "title=wold", "-M", "subtitle=The ground, water and weather of Britain under a model forest",
             "-M", "author=Fergus Fettes", "-V", "papersize=a4", "-V", "geometry:margin=22mm",
             "-V", "fontsize=10pt", "-H", str(style), "-o", str(pdf)], check=True,
        )
        pdf.replace(out / pdf.name)
    (out / "wold-references.bib").write_text(references)
    with ZipFile(out / "wold-supplement.zip", "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("appendices.md", "# wold methods supplement\n\n" + heading + appendices)
        bundle.writestr("methods.md", full)
        bundle.writestr("references.bib", references)
        for name in ("evidence.csv", "references.csv", "gaps.md", "README.md"):
            bundle.write(PAPER / name, name)
        bundle.write(ROOT / "checks/freeze.yaml", "checks/freeze.yaml")
        for folder in ("figures", "tables"):
            for path in sorted((PAPER / folder).iterdir()):
                if path.is_file():
                    bundle.write(path, path.relative_to(PAPER))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "output/pdf")
    render(cli.parse_args().out)
