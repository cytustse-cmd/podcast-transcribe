import json
import os

from transcribe_fast import autocorrect, load_terms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_basic_substitution_and_hits():
    text, hits = autocorrect("今天去朱鸡巷，又去了朱鸡巷", {"朱鸡巷": "珠玑巷"})
    assert text == "今天去珠玑巷，又去了珠玑巷"
    assert hits == {"朱鸡巷→珠玑巷": 2}


def test_prefix_protection_keeps_correct_form():
    v = {"利玛": "利玛窦"}
    assert autocorrect("利玛窦来华", v)[0] == "利玛窦来华"
    assert autocorrect("利玛来华", v)[0] == "利玛窦来华"


def test_longest_match_wins():
    v = {"山德士": "山德士X", "哈兰山德士": "哈兰·山德士"}
    assert autocorrect("哈兰山德士", v)[0] == "哈兰·山德士"


def test_no_cascading_rewrites():
    # A→B 之后，B 不应再被 B→C 改写
    v = {"甲乙": "丙丁", "丙丁": "戊己"}
    assert autocorrect("甲乙", v)[0] == "丙丁"


def test_identity_and_empty():
    assert autocorrect("abc", {}) == ("abc", {})
    assert autocorrect("南华寺", {"南华寺": "南华寺"})[0] == "南华寺"


def test_terms_json_is_consistent():
    variants, hotwords = load_terms(os.path.join(ROOT, "terms.json"))
    assert variants and hotwords
    for bad, good in variants.items():
        assert bad != good
        assert bad not in variants.values(), f"{bad} 既是错写又是正写"
    with open(os.path.join(ROOT, "terms.json"), encoding="utf-8") as fh:
        json.load(fh)


def test_normalize_punct():
    from transcribe_fast import normalize_punct
    assert normalize_punct("重新回来以后,大家都觉得值得!") == "重新回来以后，大家都觉得值得！"
    assert normalize_punct("真的吗?") == "真的吗？"
    assert normalize_punct("版本 1.2, beam=5: ok") == "版本 1.2, beam=5: ok"
    assert normalize_punct("时间 10:30") == "时间 10:30"
