from pathlib import Path

import pytest
import yaml

NOTES = sorted((Path(__file__).parents[1] / "experiments").rglob("*.yaml"))


@pytest.mark.parametrize("path", NOTES, ids=lambda p: p.name)
def test_notes_can_be_read(path):
    assert yaml.safe_load(path.read_text())
