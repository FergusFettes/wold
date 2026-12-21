"""Source registry, raw-file lookup with checksums, and the adapters."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

import requests
import yaml

REGISTRY = Path(__file__).with_name("registry.yaml")
LOCK = "raw.lock.yaml"
AGENT = {"User-Agent": "wold"}


def load_registry(path: Path = REGISTRY) -> dict[str, dict]:
    return yaml.safe_load(path.read_text())["sources"]


def sha256(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class ChecksumError(RuntimeError):
    pass


class MissingRaw(FileNotFoundError):
    pass


@dataclass
class Raw:
    """Raw files over a list of directories. The first is writable and takes downloads; the others
    are read-only (WOLD_RAW_PATH, colon separated). Every file handed out is checked against the
    registry or the download lock, and recorded in `used`."""

    dirs: list[Path]
    registry: dict[str, dict] = field(default_factory=load_registry)
    download: bool = True
    used: dict[str, dict[str, dict]] = field(default_factory=dict)

    @classmethod
    def default(cls, **kw) -> Raw:
        extra = [Path(p) for p in os.environ.get("WOLD_RAW_PATH", "").split(":") if p]
        return cls([Path("data/raw"), *extra], **kw)

    def __post_init__(self):
        self.dirs = [Path(d).expanduser() for d in self.dirs]
        self._lock_path = self.dirs[0].parent / LOCK
        self._hash_path = self.dirs[0] / ".hashes.json"
        self._hashes = json.loads(self._hash_path.read_text()) if self._hash_path.exists() else {}

    def _hash(self, p: Path) -> str:
        st = p.stat()
        key = f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        if key not in self._hashes:
            self._hashes[key] = sha256(p)
            self.dirs[0].mkdir(parents=True, exist_ok=True)
            self._hash_path.write_text(json.dumps(self._hashes, indent=0))
        return self._hashes[key]

    def lock(self) -> dict:
        return (yaml.safe_load(self._lock_path.read_text()) or {}) if self._lock_path.exists() else {}

    def exists(self, rel: str) -> bool:
        return any((d / rel).exists() for d in self.dirs)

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

    def add(self, source: str, rel: str, url: str, write) -> Path:
        """Create a raw file with write(tmp_path), and lock its checksum."""
        if not self.download:
            raise MissingRaw(f"{source}: {rel} is missing and downloads are off ({url})")
        out = self.dirs[0] / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name("part-" + out.name)
        write(tmp)
        tmp.rename(out)
        lock = self.lock() | {rel: {"source": source, "url": url, "bytes": out.stat().st_size,
                                    "sha256": sha256(out)}}
        self._lock_path.write_text(yaml.safe_dump(lock, sort_keys=True, width=110))
        return self.get(source, rel)

    def fetch_url(self, source: str, rel: str, url: str) -> Path | None:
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

            return self.add(source, rel, url, write)


def url_quote(u: str) -> str:
    return urllib.parse.quote(u, safe=":/?=&%")
