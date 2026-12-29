from pathlib import Path

import numpy as np
import pytest
import yaml
from groundwater import mound_length
from groundwater.inverse.section import LONG, RAIN, Section, exact

LAB = Path(__file__).parents[1] / "experiments" / "groundwater"


@pytest.mark.parametrize("record", sorted(LAB.rglob("*.yaml")), ids=lambda p: p.stem)
def test_replay_paths(record):
    study = yaml.safe_load(record.read_text())
    assert study["status"] == "building"
    assert record.with_suffix(".py").is_file()
    commands = [line for line in study["run"].splitlines() if line.startswith("uv run python ")]
    assert commands
    for line in commands:
        script = (LAB.parents[1] / line.split()[3]).resolve()
        assert script.parent == record.parent
        assert script.is_file()


def test_old_mound_rate_is_four_times_the_full_strip_rate():
    p = mound_length.strips([300.0], tight=np.ones((1, 1), bool))
    full = mound_length.days(p)
    np.testing.assert_allclose(mound_length.days(mound_length.original(p)), full / 4)


def test_uniform_section_discharge_and_storage():
    section = Section(np.ones((50, 10)))
    days = [2, 5, 10, 20, 30]
    head, flow = section.run(8, 0.1, days)
    expected, discharge = exact(8, 0.1, days, section.x)
    inland = section.x >= 5
    np.testing.assert_allclose(head[:, inland], expected[:, inland], atol=3e-5)
    np.testing.assert_allclose(flow / LONG, discharge / LONG, atol=2e-6)
    np.testing.assert_allclose(flow / LONG + 0.1 * head.mean(axis=1), RAIN, atol=1e-10, rtol=0)
