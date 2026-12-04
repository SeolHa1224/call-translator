import bz2

from evaluation.tatoeba import load_pairs


def _write(tmp_path, name, lines):
    (tmp_path / name).write_bytes(bz2.compress(("\n".join(lines) + "\n").encode("utf-8")))


def _fixture(tmp_path):
    _write(tmp_path, "jpn-kor_links.tsv.bz2", ["10\t200", "10\t100", "11\t101", "12\t102", "13\t999"])
    _write(tmp_path, "jpn_sentences.tsv.bz2",
           ["10\tjpn\t今日は暑い。", "11\tjpn\tはい", "12\tjpn\t右に行こう！", "13\tjpn\t誰もいない。"])
    _write(tmp_path, "kor_sentences.tsv.bz2",
           ["100\tkor\t오늘은 덥다.", "200\tkor\t오늘 덥네.", "101\tkor\t네", "102\tkor\t오른쪽으로 가자!"])


def test_first_korean_by_smallest_id(tmp_path):
    _fixture(tmp_path)
    pairs = {p.id: p for p in load_pairs(tmp_path)}
    assert pairs[10].ko == "오늘은 덥다."


def test_short_japanese_dropped(tmp_path):  # "はい"는 3자 미만
    _fixture(tmp_path)
    assert 11 not in {p.id for p in load_pairs(tmp_path)}


def test_missing_korean_sentence_skipped(tmp_path):  # 999는 kor_sentences에 없음
    _fixture(tmp_path)
    assert [p.id for p in load_pairs(tmp_path)] == [10, 12]
