"""Source registry, raw-file lookup with checksums, and the adapters."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import requests
import yaml

REGISTRY = Path(__file__).with_name("registry.yaml")
LOCK = "raw.lock.yaml"
AGENT = {"User-Agent": "wold"}


def _load(path: Path):
    return yaml.load(path.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def load_registry(path: Path = REGISTRY) -> dict[str, dict]:
    return _load(path)["sources"]


def sha256(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@contextmanager
def _exclusive(path: Path):
    """One writer at a time, across threads and processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def _replace(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as fh:
        fh.write(text)
    os.replace(fh.name, path)


class ChecksumError(RuntimeError):
    pass


class MissingRaw(FileNotFoundError):
    """A raw file is not here, and may not or cannot be fetched."""


@dataclass
class Raw:
    """Raw files over a list of directories. The first is writable and takes downloads; the others
    are read-only (WOLD_RAW_PATH, colon separated). Every file handed out is checked against the
    registry or the download lock, and recorded in `used`."""

    dirs: list[Path]
    registry: dict[str, dict] = field(default_factory=load_registry)
    download: bool = True
    used: dict[str, dict[str, dict]] = field(default_factory=dict)
    reach: object = None  # Grid of the whole cut, so blocks of it share one download

    @classmethod
    def default(cls, **kw) -> Raw:
        extra = [Path(p) for p in os.environ.get("WOLD_RAW_PATH", "").split(":") if p]
        return cls([Path("data/raw"), *extra], **kw)

    def __post_init__(self):
        self.dirs = [Path(d).expanduser() for d in self.dirs]
        self._lock_path = self.dirs[0].parent / LOCK
        self._hash_path = self.dirs[0] / ".hashes.json"
        self._lock_seen = (None, {})
        self._hashes = json.loads(self._hash_path.read_text()) if self._hash_path.exists() else {}

    def _hash(self, p: Path) -> str:
        st = p.stat()
        key = f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        if key not in self._hashes:
            self._hashes[key] = sha256(p)
            with _exclusive(self.dirs[0] / ".lock"):
                saved = json.loads(self._hash_path.read_text()) if self._hash_path.exists() else {}
                _replace(self._hash_path, json.dumps(saved | dict(self._hashes), indent=0))
        return self._hashes[key]

    def lock(self) -> dict:
        """The download lock, parsed again only when the file has changed. Do not modify it."""
        if not self._lock_path.exists():
            return {}
        st = self._lock_path.stat()
        key, seen = (st.st_ino, st.st_mtime_ns, st.st_size), self._lock_seen
        if seen[0] != key:
            seen = self._lock_seen = (key, _load(self._lock_path) or {})
        return seen[1]

    def find(self, rel: str) -> Path | None:
        """Where a file is, without checking it or counting it as used."""
        return next((d / rel for d in self.dirs if (d / rel).exists()), None)

    def need(self, rel: str) -> Path:
        """As `find`, for a file that must be there."""
        if (found := self.find(rel)) is None:
            raise MissingRaw(f"{rel} is in none of {[str(d) for d in self.dirs]}")
        return found

    def exists(self, rel: str) -> bool:
        return self.find(rel) is not None

    def get(self, source: str, rel: str) -> Path:
        """The verified local file for a path relative to a raw directory."""
        for d in self.dirs:
            p = d / rel
            if p.exists():
                digest = self._hash(p)
                known = {f["path"]: f["sha256"] for f in self.registry[source].get("files", [])}
                want = self.lock().get(rel, {}).get("sha256") if d == self.dirs[0] else None
                want = want or known.get(rel)
                if want and want != digest:
                    raise ChecksumError(f"{p}: sha256 {digest[:12]} is not the recorded {want[:12]}")
                self.used.setdefault(source, {})[rel] = {"sha256": digest, "recorded": bool(want)}
                return p
        raise MissingRaw(f"{source}: {rel} is in none of {[str(d) for d in self.dirs]}")

    def add(self, source: str, rel: str, url: str, write, newer: bool = False) -> Path:
        """Create a raw file with write(tmp_path), and lock its checksum. A file downloaded before must
        come back the same, unless `newer` says that a new edition will do."""
        if not self.download:
            raise MissingRaw(f"{source}: {rel} is missing and downloads are off ({url})")
        out = self.dirs[0] / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"part-{os.getpid()}-{out.name}")
        try:
            write(tmp)
            digest = sha256(tmp)
            known = {f["path"]: f["sha256"] for f in self.registry[source].get("files", [])}
            want = self.lock().get(rel, {}).get("sha256") or known.get(rel)
            if want and want != digest and not newer:
                raise ChecksumError(f"{url} now gives sha256 {digest[:12]}, not the {want[:12]} recorded for {rel}")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        tmp.rename(out)
        entry = {"source": source, "url": url, "bytes": out.stat().st_size, "sha256": digest}
        with _exclusive(self.dirs[0] / ".lock"):
            _replace(self._lock_path, yaml.safe_dump(self.lock() | {rel: entry}, sort_keys=True, width=110))
        return self.get(source, rel)

    def fetch_url(self, source: str, rel: str, url: str, newer: bool = False) -> Path | None:
        """Download a whole file; None if the server says it does not exist."""
        if self.exists(rel):
            return self.get(source, rel)
        if not self.download:
            raise MissingRaw(f"{source}: {rel} is missing and downloads are off ({url})")
        with requests.get(url, headers=AGENT, stream=True, timeout=600) as r:
            if r.status_code in (403, 404):
                return None
            r.raise_for_status()

            def write(tmp):
                with open(tmp, "wb") as fh:
                    for part in r.iter_content(1 << 20):
                        fh.write(part)

            return self.add(source, rel, url, write, newer)



def only_here() -> Raw:
    """The raw files on this machine, and no fetching: what checks may open."""
    return Raw.default(download=False)
