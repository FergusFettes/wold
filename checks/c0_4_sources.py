"""0.4 Every rule, constant and table in the running code has a record: measured, published, adapted, or assumed."""

from wold import provenance

CHECK = dict(id="0.4", mark="none without a record", data=[], licence="none needed", kind="open", expected="0", levels=["full"], minutes=1)


def run(level, data):
    lost = sum(len(v) for v in provenance.missing().values())
    count = provenance.tables()["count"]
    total = {s: sum(r[s] for r in count) for s in provenance.STATUSES}
    share = {f"{s} share": v / sum(total.values()) for s, v in total.items()}
    return dict(value=lost, unit="things with no record", n=sum(total.values()), passed=lost == 0, parts=share,
                note=", ".join(f"{k.split()[0]} {v:.0%}" for k, v in share.items()).replace("prior", "assumed"))
