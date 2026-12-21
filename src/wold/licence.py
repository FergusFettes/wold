"""Licence classes, build profiles, and the licence an output must carry."""

from __future__ import annotations

OPEN, ATTRIB, SHARE_ALIKE, NC, RESTRICTED = (
    "open", "open-attrib", "share-alike", "nc", "licensed-no-redistribution",
)
CLASSES = (OPEN, ATTRIB, SHARE_ALIKE, NC, RESTRICTED)
PROFILES = {
    "open": {OPEN, ATTRIB, SHARE_ALIKE},
    "noncommercial": {OPEN, ATTRIB, NC},
    # Any single class, for local work. Incompatible classes are still refused in one output.
    "everything": set(CLASSES),
}


class LicenceError(ValueError):
    pass


def check(sources: dict[str, dict], profile: str) -> None:
    """Refuse sources outside the profile, and any mix one output cannot legally carry.
    `sources` maps source id to its licence record."""
    if profile not in PROFILES:
        raise LicenceError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    for sid, lic in sources.items():
        if lic["class"] not in CLASSES:
            raise LicenceError(f"{sid}: unknown licence class {lic['class']!r}")
        if lic["class"] not in PROFILES[profile]:
            raise LicenceError(f"profile {profile!r} does not allow {sid} ({lic['class']}: {lic['name']})")
    sa = {s: v["name"] for s, v in sources.items() if v["class"] == SHARE_ALIKE}
    limited = [s for s, v in sources.items() if v["class"] in (NC, RESTRICTED)]
    if sa and limited:
        raise LicenceError(f"share-alike {sorted(sa)} and restricted {sorted(limited)} cannot share an output")
    if len(set(sa.values())) > 1:
        raise LicenceError(f"different share-alike licences cannot share an output: {sa}")


def output_licence(sources: dict[str, dict]) -> dict:
    """The most restrictive terms among the sources used. Call `check` first."""
    by = {c: sorted(s for s, v in sources.items() if v["class"] == c) for c in CLASSES}
    if by[RESTRICTED]:
        return {"name": "none: local use only", "redistribute": False, "because": by[RESTRICTED]}
    if by[NC]:
        terms = "; ".join(sorted({sources[s]["name"] for s in by[NC]}))
        return {"name": f"non-commercial, under the terms of: {terms}", "redistribute": False,
                "because": by[NC]}
    if by[SHARE_ALIKE]:
        return {"name": sources[by[SHARE_ALIKE][0]]["name"], "redistribute": True, "because": by[SHARE_ALIKE]}
    if by[ATTRIB]:
        return {"name": "CC BY 4.0, with every attribution below", "redistribute": True, "because": by[ATTRIB]}
    return {"name": "CC0 1.0", "redistribute": True, "because": by[OPEN]}


def report(sources: dict[str, dict], fields: dict[str, list[str]], profile: str) -> str:
    """Markdown licence report. `sources` maps id to the full registry entry."""
    lic = {s: v["licence"] for s, v in sources.items()}
    out = output_licence(lic)
    lines = [
        "# Licence report", "",
        f"Build profile: `{profile}`.", "",
        f"**This output must carry: {out['name']}**"
        + (f" (because of {', '.join(out['because'])})." if out["because"] else "."),
        "" if out["redistribute"] else "\nDo not redistribute without checking each source's terms.",
        "", "| Source | Licence | Class | Fields | Licence checked |", "|---|---|---|---|---|",
    ]
    for s in sorted(sources):
        used = ", ".join(sorted(f for f, ids in fields.items() if s in ids))
        lines.append(f"| {sources[s]['title']} (`{s}`) | [{lic[s]['name']}]({lic[s]['url']}) "
                     f"| {lic[s]['class']} | {used} | {lic[s]['verified']} |")
    lines += ["", "## Attribution", ""] + [f"- {lic[s]['attribution']}" for s in sorted(sources)]
    return "\n".join(lines) + "\n"
