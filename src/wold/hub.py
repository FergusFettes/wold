"""wold's own data where they lie on Hugging Face: which release to read, the store read from there block by block, and the river lines fetched once and kept.

A release never changes under a run: the name of a version is turned into the exact state of the data it stands for, and every address given out is of that state."""

import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .exchange import MapGround
from .sources import AGENT, sha256
from .store import is_remote

HUB = "https://huggingface.co"
REPO: str | None = "fergusfettes/wold-gb"  # "owner/name" of the data on the hub
VERSION = "v1"  # the release that this wold was made with
FORMAT = "wold-release/1"  # as release.FORMAT
STATE = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class Release:
    """One state of the data. `root`: its address, or a folder; `about`: its `release.json`."""

    root: str
    about: dict

    @property
    def store(self) -> str:
        """The national store, for `fetch`, `MapGround`, `datasets.tiles` and the rest."""
        return f"{self.root}/{self._one('/open/manifest.json', 'store of tiles')['path'].removesuffix('/open/manifest.json')}"

    @property
    def rivers(self) -> Path:
        """The river lines, on this machine: fetched the first time, and checked against the release."""
        f = self._one(".npz", "file of river lines", start="rivers/")
        return kept(f"{self.root}/{f['path']}", f["sha256"]) if is_remote(self.root) else Path(self.root) / f["path"]

    def _one(self, end: str, what: str, start: str = "") -> dict:
        found = [f for f in self.about["files"] if f["path"].endswith(end) and f["path"].startswith(start)]
        if len(found) != 1:
            raise ValueError(f"{self.root} holds {len(found)} of what should be one {what}")
        return found[0]


def data(version: str | None = None, repo: str | None = None) -> Release:
    """The data wold was made with. `version`: another release by its tag, "main" for the newest, or the 40 letters of one state. `repo`: "owner/name" on the hub, or a release folder on this
    machine; the environment's WOLD_DATA, if set, stands for it."""
    repo = repo or os.environ.get("WOLD_DATA") or REPO
    if repo is None:
        raise ValueError("wold's data are not published yet: say where they lie, by `repo` or WOLD_DATA, a release folder or owner/name on Hugging Face")
    here = Path(repo).expanduser()
    if (here / "release.json").is_file():
        if version is not None:
            raise ValueError(f"{here} is a folder, which has no versions")
        return _known(str(here), json.loads((here / "release.json").read_text()))
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError(f"{repo!r} is neither a release folder nor owner/name on the hub")
    version = version or VERSION
    state = version if STATE.fullmatch(version) else _get(f"{HUB}/api/datasets/{repo}/revision/{version}", f"{repo} has no version {version!r} that can be read").json()["sha"]
    root = f"{HUB}/datasets/{repo}/resolve/{state}"
    return _known(root, _get(f"{root}/release.json", f"{repo} at {version} is no release of wold").json())


def britain(bounds: Sequence[float], *, version: str | None = None, repo: str | None = None, **how: Any) -> MapGround:
    """The ground of a box of Great Britain, straight from wold's published data: `MapGround` with the national store and its river lines, and any other option of it. `bounds`: west, south, east,
    north, whole kilometres on the National Grid, in metres. Only the blocks that the box touches are read."""
    d = data(version, repo)
    return MapGround(d.store, bounds, rivers=how.pop("rivers", None) or d.rivers, **how)


def kept(url: str, mark: str) -> Path:
    """A file of the web, fetched once into WOLD_CACHE (~/.cache/wold) under its checksum, and never kept if it is not what it should be."""
    folder = Path(os.environ.get("WOLD_CACHE") or Path.home() / ".cache/wold").expanduser() / mark[:16]
    path = folder / url.rsplit("/", 1)[1]
    if path.is_file() and sha256(path) == mark:
        return path
    folder.mkdir(parents=True, exist_ok=True)
    fd, part = tempfile.mkstemp(prefix=".part-", dir=folder)
    h = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as f, requests.get(url, headers=AGENT, timeout=60, stream=True) as r:
            r.raise_for_status()
            size, done, live = int(r.headers.get("Content-Length") or 0), 0, sys.stderr.isatty()
            print(f"wold: fetching {path.name}{f', {size / 1e6:.0f} MB' if size else ''}, this once; it is kept in {folder}", file=sys.stderr, flush=True)
            for some in r.iter_content(1 << 20):
                h.update(some)
                f.write(some)
                done += len(some)
                if live and size:
                    print(f"\r  {done / size:4.0%}", end="\n" if done >= size else "", file=sys.stderr, flush=True)
        if h.hexdigest() != mark:
            raise ValueError(f"{url} does not match its release's checksum")
        os.replace(part, path)
    finally:
        Path(part).unlink(missing_ok=True)
    return path


def _get(url: str, else_: str) -> requests.Response:
    r = requests.get(url, headers=AGENT, timeout=60)
    if r.status_code in (401, 403, 404):  # the hub answers 401 for what is private and for what is not there
        raise ValueError(f"{else_}: it is not there, or not public")
    r.raise_for_status()
    return r


def _known(root: str, about: dict) -> Release:
    if about.get("format") != FORMAT:
        raise ValueError(f"{root}: release format {about.get('format')!r}, this wold reads {FORMAT!r}")
    return Release(root, about)
