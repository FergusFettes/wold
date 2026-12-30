"""Render the report PDF, bibliography and methods supplement from the public sources."""

import argparse
import re
import subprocess
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

from paper import PAPER, build, works

ROOT = PAPER.parent


TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
NOT_KNOWN = ("", "none given", "not confirmed")


def tex(text: str) -> str:
    return "".join(TEX.get(c, c) for c in text)


def author(name: str) -> str:
    """Family, Given as it stands; a body, which has no comma, in braces so that it is not cut into names."""
    return tex(name.strip()) if "," in name else f"{{{tex(name.strip())}}}"


def entry(row: dict) -> str:
    """One work as BibTeX. Fields that are not known are left out."""
    known = {k: v.strip() for k, v in row.items() if v.strip() not in NOT_KNOWN}
    where, address = known.get("journal_or_publisher", ""), known.get("doi_or_address", "")
    volume, _, number = known.get("volume", "").rstrip(")").partition("(")
    kind = "article" if volume else "phdthesis" if "thesis" in where else "misc"
    fields = {
        "title": f"{{{tex(known.get('title', row['cited_as']))}}}",
        "author": " and ".join(map(author, known["authors"].split(";"))) if "authors" in known else "",
        "year": known.get("year", ""),
        {"article": "journal", "phdthesis": "school", "misc": "howpublished"}[kind]: tex(where),
        "volume": volume, "number": number,
        "pages": re.sub(r"(?<=\d)-(?=\d)", "--", known.get("pages", "")),
        "doi": address if address.startswith("10.") else "",
        "url": address if address.startswith("http") else "",
        "note": "" if "not confirmed" not in row.values() else "Details not confirmed",
    }
    name = re.sub(r"[^a-zA-Z0-9]+", "-", unicodedata.normalize("NFKD", row["cited_as"]).encode("ascii", "ignore").decode()).strip("-")
    return f"@{kind}{{{name},\n" + "".join(f"  {k} = {{{v}}},\n" for k, v in fields.items() if v) + "}\n"


def bibliography() -> str:
    return "\n".join(map(entry, works()))


def front() -> str:
    """What stands under the title: version, day, addresses and terms, from CITATION.cff."""
    c = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    data = c["references"][0]
    rows = [f"Version {c['version']}, {c['date-released']:%-d %B %Y}. Not reviewed outside the project.",
            rf"Code: \url{{{c['repository-code']}}} (Apache 2.0)",
            rf"Data: \url{{{data['url']}}}, tag {data['version']} (CC BY 4.0)",
            "Licence of this report: CC BY 4.0"]
    return "\\begin{center}\nIndependent Researcher, Glasgow, UK\n\n\\medskip\\small\n" + "\\\\\n".join(rows) + "\n\\end{center}\n"


RECORD = re.compile(r"(?:output in )?`(?:(?:experiments|checks|scripts)/[\w./-]+|[\w-]+\.(?:yaml|py|txt)|GAP \d+)`")


def footnotes(text: str) -> str:
    """For the PDF: file names and gap numbers that stand in brackets go to the foot of the page. Tables, code, captions and headings stay as they are."""
    def move(m: re.Match) -> str:
        parts = re.split(r"[,;] (?:and )?", m[1])
        records = [p for p in parts if RECORD.fullmatch(p)]
        if not records:
            return m[0]
        files, gaps = [p for p in records if "GAP" not in p], [p.strip("`").replace("GAP", "gap") for p in records if "GAP" in p]
        note = " ".join([*([f"Record: {', '.join(files)}."] if files else []), *([f"See {' and '.join(gaps)} in the gap register."] if gaps else [])])
        kept = m[1]
        for p in records:
            kept = re.sub(r"(?:[,;] (?:and )?)?" + re.escape(p), "", kept, count=1)
        kept = re.sub(r"^[,;] ", "", kept)
        return (f" ({kept})" if kept else "") + m[2] + f"^[{note}]"

    out, code = [], False
    for line in text.split("\n"):
        code ^= line.startswith("```")
        still = code or line.startswith(("|", "#", "*Figure", "```", "!["))
        out.append(line if still else re.sub(r" \(([^()]*`[^()]*)\)([.,;:]?)", move, line))
    return "\n".join(out)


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
        source.write_text(footnotes(main))
        style = temp / "style.tex"
        style.write_text(
            r"\usepackage{xurl,fvextra,needspace}" "\n"
                         r"\widowpenalty=10000 \clubpenalty=10000 \makeatletter\@beginparpenalty=10000 \makeatother" "\n"
            r"\fvset{breaklines,breakanywhere}" "\n"
            r"\setlength{\emergencystretch}{3em}" "\n"
        )
        title = temp / "front.tex"
        title.write_text(front())
        pdf = temp / "wold-methods.pdf"
        subprocess.run(
            ["pandoc", str(source), "--from=markdown-implicit_figures+lists_without_preceding_blankline+autolink_bare_uris",
             "--resource-path", str(PAPER), "--pdf-engine=xelatex", "--toc",
             "--toc-depth=2", "-M", "title=wold", "-M", "subtitle=The ground, water and weather of Britain under a model forest",
             "-M", "author=Fergus Fettes", "-V", "papersize=a4", "-V", "geometry:margin=22mm",
             "-V", "fontsize=10pt", "-V", "block-headings", "-V", "colorlinks", "--lua-filter", str(ROOT / "scripts/paper.lua"),
             "-H", str(style), "-B", str(title), "-o", str(pdf)], check=True,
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
