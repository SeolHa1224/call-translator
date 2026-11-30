import bz2

from evaluation.tatoeba import all_japanese
from training.prepare_data import clean_line, filter_pairs, keep_pair, leak_key, split


def test_dialogue_dashes_removed():
    assert clean_line("- 行こう - うん") == "行こう うん"
    assert clean_line("♪ 歌 ♪") == "歌"
    assert clean_line("♬ 아... ♬ 멘") == "아... 멘"
    assert clean_line("（銃声）伏せろ！") == "伏せろ！"


def test_keep_pair_scripts_and_lengths():
    assert keep_pair("右に敵がいる", "오른쪽에 적이 있어")
    assert not keep_pair("OK", "오케이")  # 일본어 쪽에 가나·한자 없음
    assert not keep_pair("右に敵がいる", "right")  # 한국어 쪽에 한글 없음
    assert not keep_pair("右", "오른쪽")  # 일본어 2자 미만
    assert not keep_pair("右に敵がいる", "오" * 60)  # 비율 3.0 초과


def test_leak_key_ignores_width_space_punct():
    assert leak_key("今日は、暑い！") == leak_key("今日は暑い")
    assert leak_key("ＡＢＣです。") == leak_key("ABC です")


def test_filter_removes_leaks_and_duplicates():
    pairs = [("今日は暑い。", "오늘은 덥다."), ("今日は暑い。", "오늘 덥네."), ("右に敵がいる", "오른쪽에 적")]
    kept, stats = filter_pairs(pairs, blocked={leak_key("右に敵がいる")})
    assert kept == [("今日は暑い。", "오늘은 덥다.")]
    assert stats["raw"] == 3 and stats["after_dedup"] == 2 and stats["after_leak"] == 1


def test_filter_cleans_before_checks():
    kept, _ = filter_pairs([("- 右だ！ - うん", "- 오른쪽! - 응")], blocked=set())
    assert kept == [("右だ！ うん", "오른쪽! 응")]


def test_split_is_deterministic_and_disjoint():
    kept = [(f"日本語{i}", f"한국어{i}") for i in range(100)]
    tr1, dev1 = split(kept, n_dev=10, n_train=50, seed=0)
    tr2, dev2 = split(kept, n_dev=10, n_train=50, seed=0)
    assert (tr1, dev1) == (tr2, dev2) and len(dev1) == 10 and len(tr1) == 50
    assert not set(tr1) & set(dev1)


def test_all_japanese_reads_every_sentence(tmp_path):
    (tmp_path / "jpn_sentences.tsv.bz2").write_bytes(bz2.compress("1\tjpn\t猫\n2\tjpn\t犬が好き\n".encode("utf-8")))
    assert all_japanese(tmp_path) == ["猫", "犬が好き"]


def test_score_threshold_keeps_best_fraction():
    from training.prepare_data import score_threshold
    scores = [5.0, 1.0, 3.0, 2.0, 4.0, 0.5, 6.0, 7.0, 8.0, 9.0]  # 낮을수록 원문과 잘 맞음
    t = score_threshold(scores, keep=0.7)
    assert sum(s <= t for s in scores) == 7
    assert score_threshold(scores, keep=1.0) == 9.0
