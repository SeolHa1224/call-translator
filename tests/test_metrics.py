import pytest

from evaluation.metrics import cer, chrf, edit_distance, normalize


def test_normalize_strips_punct_space_and_width():
    assert normalize("ＡＢＣ、 ｶﾀｶﾅ。「です」！") == "ABCカタカナです"


def test_edit_distance():
    assert edit_distance("きょうは", "きょわ") == 2
    assert edit_distance("", "abc") == 3


def test_cer_is_corpus_level():
    assert cer(["あいう", "えお"], ["あいう", ""]) == 2 / 5


def test_cer_all_dropped_is_one():
    assert cer(["今日のニュース"], [""]) == 1.0


def test_cer_empty_reference_does_not_crash():
    assert cer(["。"], [""]) == 0.0


def test_chrf_identical_is_100():
    assert chrf(["안녕하세요"], ["안녕하세요"]) == pytest.approx(100.0)


def test_chrf_disjoint_is_0():
    assert chrf(["가나다"], ["라마바"]) == 0.0


def test_chrf_partial_matches_sacrebleu_definition():
    # 1-gram P=1 R=2/3, 2-gram P=1 R=1/2, 3~6-gram은 가설에 없어 제외 → F2 = 35/55
    assert chrf(["abc"], ["ab"]) == pytest.approx(100 * 35 / 55)


def test_chrf_ignores_whitespace():
    assert chrf(["안녕 하세요"], ["안녕하세요"]) == pytest.approx(100.0)


def test_chrf_is_corpus_level():
    # 문장별 평균이 아니라 n-gram 개수를 전부 더해서 계산: P=1, R=(5/6+3/4+1/2)/3=25/36 → F2=125/169
    assert chrf(["abc", "abc"], ["abc", "ab"]) == pytest.approx(100 * 125 / 169)
