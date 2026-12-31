"""Reading wold's published data (hub.py), from a small server that answers as the hub does. Nothing here reaches the network."""

import json
import shutil
import socket
import subprocess
import sys
import time

import numpy as np
import pytest
from conftest import BOX

import wold
from wold import hub, release
from wold.rivers import BRITAIN, Network

STATE = "a" * 40


@pytest.fixture(scope="module")
def folder(store, tmp_path_factory):
    at = tmp_path_factory.mktemp("published")
    f, cell = np.ones(3, "f4"), np.array([(BRITAIN[3] - BOX.ymax) // 50 * 13_200 + BOX.xmin // 50 + 20 * 13_200 * i + 10 for i in range(3)], int)
    Network(cell, np.array([1, 2, -1], "i4"), 5 * f, f, f, f * 0.01, np.arange(3, dtype="i4"), np.ones((3, 12), "f4"), BRITAIN).save(at / "lines.npz")
    return release.build([release.from_store(store[0], "natural", "0" * 40), release.from_rivers(at / "lines.npz", "rivers", "0" * 40, "recorded")], at / "out")["open"]


@pytest.fixture(scope="module")
def server(folder, tmp_path_factory):
    root = tmp_path_factory.mktemp("web")
    shutil.copytree(folder, root / f"datasets/someone/ground/resolve/{STATE}")
    (root / "api/datasets/someone/ground/revision").mkdir(parents=True)
    for tag in (hub.VERSION, "main"):
        (root / f"api/datasets/someone/ground/revision/{tag}").write_text(json.dumps({"sha": STATE}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "-d", str(root)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.terminate()


@pytest.fixture
def web(server, tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "HUB", server)
    monkeypatch.setenv("WOLD_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("WOLD_DATA", raising=False)
    return tmp_path / "cache"


def test_one_call_gives_the_ground_with_its_rivers_and_shore(web, folder, monkeypatch):
    far = wold.britain(BOX.bounds, repo="someone/ground")
    assert far.shore and STATE in far.settings()["given"]["store"]["path"]
    monkeypatch.setenv("WOLD_DATA", str(folder))
    near = wold.britain(BOX.bounds)
    a, b = far.forcing(range(1)), near.forcing(range(1))
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    again = wold.MapGround.again(far.settings())
    np.testing.assert_array_equal(again.forcing(range(1))["water_depth"], a["water_depth"])


def test_rivers_are_fetched_once_and_mended_if_they_are_broken(web, monkeypatch):
    d = hub.data(repo="someone/ground")
    path, whole = d.rivers, d.rivers.read_bytes()
    assert path.is_relative_to(web) and [p.name for p in path.parent.iterdir()] == ["lines.npz"]
    path.write_bytes(b"half")
    assert d.rivers.read_bytes() == whole
    monkeypatch.setattr(hub.requests, "get", lambda *a, **k: pytest.fail("fetched again"))
    assert d.rivers == path


def test_a_file_that_is_not_what_it_should_be_is_not_kept(web, server):
    with pytest.raises(ValueError, match="checksum"):
        hub.kept(f"{server}/datasets/someone/ground/resolve/{STATE}/release.json", "0" * 64)
    assert not [p for p in web.rglob("*") if p.is_file()]


def test_what_is_not_there_is_said_plainly(web, folder, tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "REPO", None)
    with pytest.raises(ValueError, match="not published yet"):
        hub.data()
    with pytest.raises(ValueError, match="no version 'v9'.*not public"):
        hub.data("v9", "someone/ground")
    with pytest.raises(ValueError, match="neither a release folder"):
        hub.data(repo="nowhere")
    with pytest.raises(ValueError, match="no versions"):
        hub.data("v1", str(folder))
    (tmp_path / "release.json").write_text(json.dumps({"format": "wold-release/9", "files": []}))
    with pytest.raises(ValueError, match="release format"):
        hub.data(repo=str(tmp_path))
    assert hub.FORMAT == release.FORMAT
