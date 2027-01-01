from auger_texture import top


def test_field_textures_need_one_group_throughout():
    assert top([(0, 10, "humose clay"), (10, 45, "silty clay loam")]) == "fine"
    assert top([(0, 30, "fine sandy silt loam")]) == "medium"
    assert top([(0, 30, "loamy medium sand")]) == "coarse"
    for second in ((11, 30, "clay"), (9, 30, "clay"), (10, 29, "clay"), (10, 40, "peat"), (10, 40, "sand")):
        assert top([(0, 10, "clay"), second]) is None
