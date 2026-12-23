"""0.5 Each source states its licence, and each profile lets through only what its licence allows."""

from wold import licence
from wold.sources import load_registry

CHECK = dict(id="0.5", mark="none without a licence, and no forbidden source let through", data=[], licence="none needed", kind="open", expected="0", levels=["full"], minutes=1)


def run(level, data):
    each = {s: v["licence"] for s, v in load_registry().items()}
    bad = [s for s, v in each.items() if v["class"] not in licence.CLASSES or not all(v.get(k) for k in ("name", "url", "attribution", "verified"))]
    for s, v in each.items():
        try:
            licence.check({s: v}, "open")
            if licence.output_licence({s: v})["redistribute"] is not True:
                bad.append(s)
        except licence.LicenceError:
            pass
    return dict(value=len(bad), unit="sources at fault", n=len(each), passed=not bad, note=", ".join(bad))
