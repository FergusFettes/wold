import pytest
from texture_depth import texture, whole_minutes
from texture_support import FRACTIONS, complete, stages_for


def layers(lo, hi):
    return [dict(property=k, upper_depth=str(lo), lower_depth=str(hi), value_avg="0") for k in FRACTIONS]


def test_complete_topsoil():
    assert complete(layers(12, 45) + layers(0, 12))
    assert not complete(layers(0, 30)[:-1])


@pytest.mark.parametrize("start", [9, 11])
def test_gap_or_overlap_in_one_fraction(start):
    rows = layers(0, 10) + layers(10, 30)
    rows[-1]["upper_depth"] = str(start)
    assert not complete(rows)


def test_location_and_margin():
    assert stages_for("unknown", True, 500, 500) == ["classified", "full"]
    assert "clear" not in stages_for("Circa 100 m", True, 1100, 500)
    assert "clear" not in stages_for("Circa 100 m", True, 500, 1900)
    assert "inside" in stages_for("Circa 100 m", True, 1101, 1899)
    assert "inside" not in stages_for("Circa 100 m", False, 500, 500)
    assert whole_minutes(dict(longitude="-1.3333", latitude="52.1667"))
    assert not whole_minutes(dict(longitude="-1.3334", latitude="52.1667"))


def test_cut_inside_second_layer():
    rows = layers(0, 10) + layers(10, 25)
    for row, value in zip(rows, (5, 90, 5, 65, 15, 20), strict=True):
        row.update(profile_id="p", value_avg=str(value))
    assert complete(rows, 20)
    assert not complete(rows)
    assert texture("p", rows, 10) == "coarse"
    assert texture("p", rows, 20) == "fine"


def test_subsoil_cuts_and_shared_measurements():
    from texture_below import band, pairs

    rows = layers(0, 35) + layers(35, 60) + layers(60, 100)
    for row, value in zip(rows, (5, 90, 5, 65, 15, 20, 5, 90, 5), strict=True):
        row.update(profile_id="p", value_avg=str(value))
    assert band("p", rows, 30) == ("fine", True)
    assert band("p", rows, 60) == ("coarse", False)
    assert band("p", rows[:-1], 60) is None
    profile = dict(profile_id="p", site_id="s", dataset_code="survey")
    assert len(pairs([(profile, rows)], 30)) == 1
    assert not pairs([(profile, rows)] * 2, 30)


def test_one_layer_reaches_both_outer_bands():
    from texture_below import band

    rows = layers(0, 90)
    for row, value in zip(rows, (5, 90, 5), strict=True):
        row.update(profile_id="p", value_avg=str(value))
    assert band("p", rows, 60) == ("coarse", True)


def test_survey_guess_excludes_whole_square():
    from texture_blocks import predict, score

    gains = score({
        "a": (1, "s", "fine", "fine"),
        "b": (1, "s", "fine", "fine"),
        "c": (1, "s", "fine", "fine"),
        "d": (2, "s", "fine", "coarse"),
    })
    assert gains[1] == {"top": 3, "both": 0}
    assert gains[2] == {"top": 0, "both": 0}
    train = [("s", "fine", "medium"), ("s", "fine", "fine"), ("s", "coarse", "fine")]
    assert predict(train, "s", "fine") == ("fine", "fine", "fine")
    assert predict(train, "other", "medium") == ("fine", "medium", "fine")


def test_rise_uses_full_texture_and_leaves_out_neighbours_in_square():
    from texture_below import band
    from texture_rise import errors, rate

    rows = layers(60, 90)
    for row, value in zip(rows, (15, 20, 65), strict=True):
        row.update(profile_id="p", value_avg=str(value))
    assert band("p", rows, 60, detailed=True) == ("silt_loam", False)
    assert band("p", rows, 60) == ("medium", False)
    sites = [
        ("a", 1, "s", "silt_loam", "loam"),
        ("b", 1, "s", "sand", "sand"),
        ("c", 2, "s", "clay", "clay"),
        ("d", 3, "other", "loam", "loam"),
    ]
    delta = rate("clay", 1) - rate("loam", 1)
    assert next(errors(sites, 1)) == pytest.approx([delta / 2, delta, 7.725976])


def test_demand_limits_each_supply_before_taking_median():
    from texture_demand import scores
    from texture_rise import rate

    rows = [
        ("a", 1, "s", "loam", "silt_loam"),
        ("b", 1, "s", "sand", "sand"),
        ("c", 2, "other", "sand", "sand"),
        ("d", 3, "other", "silt_loam", "silt_loam"),
    ]
    # Survey absent outside square 1. Its fallback averages sand and capped silt loam.
    pooled = (2 - rate("sand", 1)) / 2
    assert next(scores(rows, 1, 2)) == pytest.approx([pooled, pooled, 2 - rate("loam", 1)])
    assert next(scores(rows, 1, 0)) == [0, 0, 0]


def test_missing_textures_match_individual_demand_scores():
    import numpy as np
    from texture_demand import scores
    from texture_missing import CHOICES, MISSING, gains, supplies

    a, b = MISSING
    rows = [
        ("a", 1, "s", a, b),
        ("b", 1, "s", b, "loam"),
        ("c", 2, "s", "sand", a),
        ("d", 3, "s", "clay", "silt_loam"),
    ]
    batch = gains(np.array([1, 1, 2, 3]), supplies(rows, 1, 2))
    assert batch.shape == (4, 64)
    for i, choice in enumerate(CHOICES):
        names = dict(zip(MISSING, choice, strict=True))
        mapped = [
            (*site, names.get(t, t), names.get(u, u)) for *site, t, u in rows
        ]
        expected = [p - t for p, _, t in scores(mapped, 1, 2)]
        assert batch[:, i] == pytest.approx(expected)


def test_group_median_excludes_whole_square_and_keeps_original_texture():
    import numpy as np
    from texture_groups import errors

    rows = [
        ("a", (0, 0), "s", "sandy_clay_loam", "sand"),
        ("b", (0, 0), "s", "clay", "sand"),
        ("c", (1, 0), "s", "sand", "sand"),
        ("d", (2, 0), "t", "clay", "sand"),
        ("e", (3, 0), "t", "loam", "sand"),
    ]
    water = np.array([[1, 0], [1, 0], [1, 2], [1, 6], [1, 4]], dtype=float)
    misses = errors(rows, water[:, :, None])[:, :, 0]
    # First two share a square. Only d can supply their fine group.
    assert misses[0].tolist() == [4, 2, 6, 1]
    # No other coarse topsoil. Pool the four remaining sites.
    assert misses[2].tolist() == [0, 2, 0, 1]


def test_detail_uses_outside_names_then_falls_back_to_pool():
    import numpy as np
    from texture_detail import paired

    rows = [
        ("a", 1, "s", "loam", "sand"),
        ("b", 1, "s", "loam", "sand"),
        ("c", 2, "s", "loam", "sand"),
        ("d", 3, "s", "silt_loam", "sand"),
        ("e", 4, "s", "sand", "sand"),
    ]
    gains = paired(rows, np.array([[0], [10], [2], [6], [8]]))
    # For a, outside medians are 6 pooled, 4 medium and 2 loam.
    assert gains[:, 0, 0].tolist() == [4, 2]
    # Only d has silt loam. Pool gives 5 against 2 for medium.
    assert gains[:, 3, 0].tolist() == [0, 3]
