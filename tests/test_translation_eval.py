from evaluation.tatoeba import Pair
from evaluation.translation_eval import CANDIDATES, choose, load_or_make_manifest, make_blind, measure


def test_choose_first_small_model_within_3_points():
    rows = [{"name": "s", "chrf": 40, "median_s": .1, "free_mb": 3000},
            {"name": "m", "chrf": 48, "median_s": .2, "free_mb": 2000},
            {"name": "l", "chrf": 50, "median_s": .3, "free_mb": 1000}]
    assert choose(rows, deepl_chrf=50) == "m"


def test_choose_skips_too_slow_or_no_memory():
    rows = [{"name": "s", "chrf": 49, "median_s": .7, "free_mb": 3000},
            {"name": "m", "chrf": 49, "median_s": .2, "free_mb": 300},
            {"name": "l", "chrf": 45, "median_s": .3, "free_mb": 900}]
    assert choose(rows, deepl_chrf=50) == "l"  # 3점 안은 없음 → 조건 지키는 것 중 최고


def test_choose_none_when_nothing_fits():
    assert choose([{"name": "s", "chrf": 49, "median_s": .9, "free_mb": 3000}], 50) is None


def test_choose_skips_failed_rows():
    rows = [{"name": "s", "error": "download failed"},
            {"name": "m", "chrf": 49, "median_s": .2, "free_mb": 2000}]
    assert choose(rows, deepl_chrf=50) == "m"


def test_manifest_reused(tmp_path):
    pairs = [Pair(i, f"日本語{i}", f"한국어{i}") for i in range(10)]
    first = load_or_make_manifest(tmp_path / "m.txt", pairs[:])
    assert load_or_make_manifest(tmp_path / "m.txt", list(reversed(pairs))) == first


def test_blind_key_matches_order():
    sample = [Pair(i, f"日{i}", f"한{i}") for i in range(30)]
    md, key = make_blind(sample, [f"A{i}" for i in range(30)], [f"B{i}" for i in range(30)], n=20)
    assert len(key) == 20 and set(key) <= {"a", "b"}
    assert "A" not in md.split("\n")[0]  # 첫 줄(제목)에 어느 쪽인지 안 드러남
    first_block = md.split("\n\n")[1]
    shown_first = first_block.split("\n")[1]  # "1) ..." 줄
    assert shown_first.split(") ", 1)[1].startswith("A" if key[0] == "a" else "B")


def test_measure_scores_and_times():
    class Echo:
        def translate(self, text, source, target, context=""):
            return {"日本": "일본"}.get(text, "")
    r = measure(Echo(), [Pair(1, "日本", "일본"), Pair(2, "猫", "고양이")])
    assert 0 < r["chrf"] < 100 and r["hyps"] == ["일본", ""] and r["median_s"] >= 0


def test_deepl_batched_and_cached(tmp_path):
    from types import SimpleNamespace

    from evaluation.translation_eval import measure_deepl

    class Client:
        calls = []

        def translate_text(self, texts, **kw):
            self.calls.append(len(texts))
            return [SimpleNamespace(text=f"번역{t}") for t in texts]

    sample = [Pair(i, str(i), f"번역{i}") for i in range(120)]
    c = Client()
    r = measure_deepl(c, sample, tmp_path / "deepl.json")
    assert c.calls == [50, 50, 20] and r["hyps"][7] == "번역7" and r["chrf"] == 100.0
    measure_deepl(c, sample, tmp_path / "deepl.json")  # 두 번째는 저장해 둔 결과를 쓴다(한도 절약)
    assert c.calls == [50, 50, 20]


def test_candidates_smallest_first():
    assert [n for n, _ in CANDIDATES] == ["Qwen3-0.6B", "NLLB-600M", "Qwen3-1.7B", "NLLB-1.3B", "Qwen3-4B"]


OLD = {"chrf": 30.9, "median_s": 0.10, "added_mb": 1000}


def test_adopt_needs_two_points():
    from evaluation.translation_eval import adopt
    assert adopt(OLD, {**OLD, "chrf": 32.9})[0]
    assert not adopt(OLD, {**OLD, "chrf": 32.8})[0]


def test_adopt_rejects_slower_or_bigger():
    from evaluation.translation_eval import adopt
    assert not adopt(OLD, {**OLD, "chrf": 40, "median_s": 0.13})[0]
    ok, why = adopt(OLD, {**OLD, "chrf": 40, "added_mb": 1201})
    assert not ok and "메모리" in why


def test_cli_candidate_and_only():
    from evaluation.translation_eval import parse_args
    args = parse_args(["--candidate", "NLLB-600M-ft", "C:/m/ft", "--only", "NLLB-600M", "NLLB-600M-ft"])
    assert args.candidate == [["NLLB-600M-ft", "C:/m/ft"]] and args.only == ["NLLB-600M", "NLLB-600M-ft"]
    assert parse_args([]).candidate == [] and parse_args([]).only is None
