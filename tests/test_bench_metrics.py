from bench import lev, norm


def test_lev():
    assert lev("", "") == 0
    assert lev("abc", "abc") == 0
    assert lev("kitten", "sitting") == 3
    assert lev("珠玑巷", "朱鸡巷") == 2


def test_norm_strips_punct_and_annotations():
    assert norm("你好，世界！〖笑〗（旁白）ok") == "你好世界ok"
