from evaluation.metrics import cer, edit_distance, normalize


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
