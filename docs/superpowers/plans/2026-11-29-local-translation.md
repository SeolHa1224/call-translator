# 키 없이 쓰는 로컬 번역 — 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** DeepL 키가 없으면 GPU에서 도는 작은 번역 모델로 일본어→한국어를 번역하고, 그 모델을 공개 평가(Tatoeba, chrF)로 고른다.

**Architecture:** `translate.py`에 `LocalTranslator`(CTranslate2, 기존 `Translator`와 같은 `translate()`)를 추가한다. 평가 스크립트는 앱과 같은 `LocalTranslator`/`Translator`를 그대로 불러 점수·시간·메모리를 잰다. `app.py`는 키 유무로 번역기를 고른다.

**Tech Stack:** Python 3.12, ctranslate2 4.9.1, tokenizers 0.23, huggingface_hub 2.5 (모두 faster-whisper와 함께 이미 설치됨), pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-local-translation-design.md`

## Global Constraints

- 실행 파이썬: `.venv\Scripts\python` (pip는 `.venv\Scripts\python -m pip`). 테스트: `.venv\Scripts\python -m pytest -q`.
- 앱 실행에 새 무거운 의존성(torch, transformers) 금지. `sentencepiece`도 쓰지 않는다(`tokenizer.json`을 `tokenizers`로 읽음).
- 게이트 저장소 금지. 후보 저장소는 스펙의 5개 그대로.
- GPU compute_type은 Whisper와 같은 `int8_float16`, device `cuda`.
- 고르는 규칙: Whisper large-v3와 함께 올렸을 때 남는 GPU 메모리 ≥ 0.5GB, 문장당 번역 시간 중앙값 ≤ 0.5초, 이 둘을 지키는 후보 중 작은 순으로 DeepL과 chrF 차이 ≤ 3점인 첫 후보. 없으면 두 조건을 지키는 후보 중 chrF 최고.
- 평가 데이터 원문·모델 출력은 커밋 금지: `evaluation/data/`, `evaluation/out/`(이미 gitignore). 커밋하는 건 문장 ID 목록뿐.
- `config.json`(DeepL 키)은 읽기만, 출력·로그에 키를 찍지 않는다.
- 다운로드(Tatoeba 약 3.6MB, 모델 합계 약 8.4GB)는 Task 5에서 사용자에게 크기를 알리고 허락받은 뒤에만.
- 커밋·푸시는 사용자가 요청할 때만 — 각 Task 끝에 커밋 단계를 두지 않는다.
- 코드 주석·사용자 메시지는 기존 코드처럼 한국어.

## Review Focus

1. LLM이 번역 뒤에 설명·괄호 발음·따옴표를 붙이거나 맥락 문장까지 번역함 → 첫 줄만, 감싼 따옴표/「」 제거 (Task 3 `test_cleanup_*`).
2. 아주 짧은 콜("ナイス", "うん") → 빈 문자열이 아닌 번역을 돌려주고 죽지 않음 (Task 3 `test_short_input_*`).
3. 모델이 끝 토큰을 안 내고 계속 생성 → 생성 길이 상한으로 지연이 묶임 (Task 3 `test_generation_is_capped`).
4. 키 없음 + `listen_lang`/`my_lang`이 ja/ko가 아님 → 조용히 돌지 않고 자막 창에 안내 (Task 6 `test_no_key_other_langs_refused`).
5. 첫 실행 때 오프라인이라 모델을 못 받음 → 앱이 죽지 않고 "시작 실패: …" 줄 (Task 6 `test_download_failure_becomes_error`).

---

### Task 1: chrF 지표

**Files:**
- Modify: `evaluation/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces: `chrf(refs: list[str], hyps: list[str]) -> float` — 0~100, 코퍼스 단위.

- [ ] **Step 1: 실패하는 테스트 작성** (`tests/test_metrics.py`에 추가)

```python
from evaluation.metrics import chrf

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
```

(`pytest` import가 파일에 없으면 추가.)

- [ ] **Step 2: 실패 확인** — `.venv\Scripts\python -m pytest tests/test_metrics.py -q` → `ImportError: cannot import name 'chrf'`.

- [ ] **Step 3: `chrf` 구현** — sacrebleu chrF 기본값과 같은 정의: 공백 제거, 글자 n-gram n=1..6, β=2. 문장마다 n별로 (가설 n-gram 수, 정답 n-gram 수, 겹친 수 = Counter 교집합 합)을 구해 전체 문장에 대해 더한다. 가설·정답 모두 n-gram이 있는 n만 골라 정밀도·재현율을 각각 평균한 뒤 `F = (1+β²)·P·R / (β²·P + R) × 100`. 평균할 n이 없거나 P+R=0이면 0.0.

- [ ] **Step 4: 통과 확인** — 같은 명령 → 모두 PASS.

---

### Task 2: Tatoeba 일본어–한국어 쌍 읽기

**Files:**
- Create: `evaluation/tatoeba.py`
- Test: `tests/test_tatoeba.py`

**Interfaces:**
- Produces:
  - `class Pair(NamedTuple): id: int; ja: str; ko: str` (`id`는 일본어 문장 ID)
  - `URLS: dict[str, str]` — 파일 이름 → 주소
  - `download(data_dir: Path) -> None`
  - `load_pairs(data_dir: Path) -> list[Pair]` — ID 오름차순

주소(2026-11-29 존재 확인):
```
jpn-kor_links.tsv.bz2  https://downloads.tatoeba.org/exports/per_language/jpn/jpn-kor_links.tsv.bz2
jpn_sentences.tsv.bz2  https://downloads.tatoeba.org/exports/per_language/jpn/jpn_sentences.tsv.bz2
kor_sentences.tsv.bz2  https://downloads.tatoeba.org/exports/per_language/kor/kor_sentences.tsv.bz2
```
형식: links는 `jpn_id\tkor_id`, sentences는 `id\tlang\ttext` (탭 구분, 헤더 없음).

- [ ] **Step 1: 실패하는 테스트 작성** — `tmp_path`에 bz2 파일 3개를 직접 만들어 쓴다(네트워크 없음).

```python
def _write(tmp_path, name, lines):
    (tmp_path / name).write_bytes(bz2.compress(("\n".join(lines) + "\n").encode("utf-8")))

def _fixture(tmp_path):
    _write(tmp_path, "jpn-kor_links.tsv.bz2", ["10\t200", "10\t100", "11\t101", "12\t102", "13\t999"])
    _write(tmp_path, "jpn_sentences.tsv.bz2", ["10\tjpn\t今日は暑い。", "11\tjpn\tはい", "12\tjpn\t右に行こう！", "13\tjpn\t誰もいない。"])
    _write(tmp_path, "kor_sentences.tsv.bz2", ["100\tkor\t오늘은 덥다.", "200\tkor\t오늘 덥네.", "101\tkor\t네", "102\tkor\t오른쪽으로 가자!"])

def test_first_korean_by_smallest_id(tmp_path):
    _fixture(tmp_path)
    pairs = {p.id: p for p in load_pairs(tmp_path)}
    assert pairs[10].ko == "오늘은 덥다."

def test_short_japanese_dropped(tmp_path):   # "はい"는 3자 미만
    _fixture(tmp_path)
    assert 11 not in {p.id for p in load_pairs(tmp_path)}

def test_missing_korean_sentence_skipped(tmp_path):   # 999는 kor_sentences에 없음
    _fixture(tmp_path)
    assert [p.id for p in load_pairs(tmp_path)] == [10, 12]
```

- [ ] **Step 2: 실패 확인** — `.venv\Scripts\python -m pytest tests/test_tatoeba.py -q` → `ModuleNotFoundError`.

- [ ] **Step 3: 구현** — `download`는 `evaluation/reazon.py`의 `download_tiny`와 같은 방식(urllib, `.part` 후 rename, 있으면 건너뜀). `load_pairs`는 파일이 없으면 `download` 호출, `bz2.open(..., "rt", encoding="utf-8")`로 읽고, 일본어 3자 미만(공백 제외 `len`) 제외, 일본어 하나에 한국어가 여럿이면 한국어 ID가 가장 작은 것. 모듈 docstring에 라이선스(CC BY 2.0 FR)와 "원문은 재배포하지 않고 ID만 커밋" 명시.

- [ ] **Step 4: 통과 확인** — 같은 명령 → PASS.

---

### Task 3: `LocalTranslator`

**Files:**
- Modify: `translate.py`
- Test: `tests/test_translate.py`

**Interfaces:**
- Produces:
  - `class LocalTranslator: __init__(self, repo: str, device: str = "cuda", compute_type: str = "int8_float16")`
  - `LocalTranslator.translate(self, text: str, source: str, target: str, context: str = "") -> str` — 기존 `Translator`와 같은 시그니처. `source`/`target`은 `"ja"`/`"ko"`만 지원(그 외 `ValueError`).
  - `LocalTranslator.label: str` — 자막 창에 띄울 이름, 예: `"로컬(Qwen3-1.7B-ct2-int8)"` (저장소 이름의 `/` 뒤).
  - 모듈 함수 `build_chat_prompt(text: str, context: str, no_think: bool) -> str`, `clean_output(raw: str) -> str` (테스트용으로 공개).
  - `MAX_NEW_TOKENS = 96`

종류 판별: 저장소 이름에 `nllb`가 있으면 NLLB, 아니면 ChatML(Qwen). `no_think`는 저장소 이름에 `Qwen3`가 있고 `Instruct-2507`이 없을 때 True.

- [ ] **Step 1: 실패하는 테스트 작성** — 실제 모델 없이: `LocalTranslator.__new__`로 만들고 `_kind`, `_gen`(가짜 생성기), `_tok`(가짜 토크나이저)를 직접 넣는다. 생성자의 다운로드·로딩은 `_load()` 메서드로 분리해 테스트에서 건너뛴다.

```python
def test_prompt_has_system_context_and_empty_think():
    p = build_chat_prompt("右だ", "敵が来た", no_think=True)
    assert p.startswith("<|im_start|>system\n")
    assert "敵が来た" in p and "右だ" in p
    assert p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

def test_prompt_without_context_or_think():
    p = build_chat_prompt("右だ", "", no_think=False)
    assert "敵が来た" not in p and p.endswith("<|im_start|>assistant\n")

def test_cleanup_takes_first_line_and_strips_quotes():
    assert clean_output('「오른쪽이야」\n(설명: migi는 오른쪽)') == "오른쪽이야"
    assert clean_output('"오른쪽이야"  ') == "오른쪽이야"

def test_short_input_returns_translation():   # 가짜 생성기가 "나이스"를 돌려줌
    tr = _fake_chatml(output="나이스")
    assert tr.translate("ナイス", "ja", "ko") == "나이스"

def test_generation_is_capped():
    tr = _fake_chatml(output="x")
    tr.translate("右", "ja", "ko")
    assert tr._gen.kwargs["max_length"] == MAX_NEW_TOKENS
    assert tr._gen.kwargs["include_prompt_in_result"] is False

def test_nllb_uses_language_codes():
    tr = _fake_nllb(output_tokens=["kor_Hang", "▁오른쪽"])
    tr.translate("右", "ja", "ko")
    assert tr._gen.source[0][0] == "jpn_Jpan" and tr._gen.source[0][-1] == "</s>"
    assert tr._gen.kwargs["target_prefix"] == [["kor_Hang"]]

def test_other_languages_rejected():
    with pytest.raises(ValueError):
        _fake_chatml(output="x").translate("hello", "en", "ko")
```

`_fake_chatml` / `_fake_nllb`는 테스트 파일 안의 작은 헬퍼(가짜 `generate_batch`/`translate_batch`가 받은 인자를 `kwargs`·`source`에 기억하고 정해진 출력을 돌려줌). 가짜 토크나이저는 `encode(s, add_special_tokens=False)`가 `.tokens`(글자 리스트)를, `decode(ids)`·`token_to_id`가 왕복 가능한 값을 주면 된다.

- [ ] **Step 2: 실패 확인** — `.venv\Scripts\python -m pytest tests/test_translate.py -q` → ImportError.

- [ ] **Step 3: 구현**
  - `_load()`: `huggingface_hub.snapshot_download(repo)` → 경로, `tokenizers.Tokenizer.from_file(경로/"tokenizer.json")`, NLLB면 `ctranslate2.Translator`, 아니면 `ctranslate2.Generator` (device, compute_type).
  - 시스템 문구(고정): `"You translate Japanese game voice chat into natural casual Korean. Output only the Korean translation of the last message, nothing else."`
  - 사용자 내용: 맥락이 있으면 `"Earlier messages (context only, do not translate):\n{context}\n\nTranslate:\n{text}"`, 없으면 `text`.
  - ChatML: `<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n` + (`no_think`면 `<think>\n\n</think>\n\n`).
  - Generator 호출: `generate_batch([tokens], max_length=MAX_NEW_TOKENS, sampling_topk=1, include_prompt_in_result=False, end_token=["<|im_end|>", "<|endoftext|>"])`, `tok.decode(result.sequences_ids[0])` → `clean_output`.
  - NLLB 호출: 소스 `["jpn_Jpan", *tok.encode(text, add_special_tokens=False).tokens, "</s>"]`, `translate_batch([src], target_prefix=[["kor_Hang"]], beam_size=4, max_decoding_length=MAX_NEW_TOKENS)`, 결과 첫 가설에서 첫 토큰(`kor_Hang`) 제외 후 `token_to_id` → `decode`. 맥락은 쓰지 않는다.
  - `clean_output`: 앞뒤 공백 제거 → 첫 비어 있지 않은 줄 → 양끝의 `"`, `'`, `「」`, `『』` 한 겹 제거 → 다시 strip.

- [ ] **Step 4: 통과 확인** — `.venv\Scripts\python -m pytest tests/test_translate.py -q` → PASS (기존 DeepL 테스트 포함).

---

### Task 4: 번역 평가 스크립트

**Files:**
- Create: `evaluation/translation_eval.py`
- Test: `tests/test_translation_eval.py`

**Interfaces:**
- Consumes: `chrf` (Task 1), `load_pairs`/`Pair` (Task 2), `LocalTranslator` (Task 3), 기존 `translate.Translator`, `app.load_config`, `asr.Recognizer`.
- Produces:
  - `CANDIDATES: list[tuple[str, str]]` — (표시 이름, 저장소), 스펙의 5개를 작은 순으로.
  - `pick_sample(pairs: list[Pair], n: int = 300, seed: int = 0) -> list[Pair]`
  - `load_or_make_manifest(path: Path, pairs: list[Pair]) -> list[Pair]` — 한 줄에 일본어 ID 하나. 있으면 그 ID들만.
  - `measure(translator, sample: list[Pair]) -> dict` — `{"chrf", "median_s", "hyps"}`
  - `choose(rows: list[dict], deepl_chrf: float) -> str | None` — 고르는 규칙을 그대로 구현, 행은 `{"name","chrf","median_s","free_mb"}`, 작은 순 정렬된 상태로 받음.
  - `make_blind(sample, a_hyps, b_hyps, n=20, seed=0) -> tuple[str, list[str]]` — 마크다운(문장마다 일본어, 번역 1/번역 2)과 정답 키(각 문장에서 1번이 어느 쪽인지: `"a"`/`"b"`).
  - `main()` — 실행: `.venv\Scripts\python -m evaluation.translation_eval`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_choose_first_small_model_within_3_points():
    rows = [{"name": "s", "chrf": 40, "median_s": .1, "free_mb": 3000},
            {"name": "m", "chrf": 48, "median_s": .2, "free_mb": 2000},
            {"name": "l", "chrf": 50, "median_s": .3, "free_mb": 1000}]
    assert choose(rows, deepl_chrf=50) == "m"

def test_choose_skips_too_slow_or_no_memory():
    rows = [{"name": "s", "chrf": 49, "median_s": .7, "free_mb": 3000},
            {"name": "m", "chrf": 49, "median_s": .2, "free_mb": 300},
            {"name": "l", "chrf": 45, "median_s": .3, "free_mb": 900}]
    assert choose(rows, deepl_chrf=50) == "l"   # 3점 안은 없음 → 조건 지키는 것 중 최고

def test_choose_none_when_nothing_fits():
    assert choose([{"name": "s", "chrf": 49, "median_s": .9, "free_mb": 3000}], 50) is None

def test_manifest_reused(tmp_path):
    pairs = [Pair(i, f"日本語{i}", f"한국어{i}") for i in range(10)]
    first = load_or_make_manifest(tmp_path / "m.txt", pairs[:])
    assert load_or_make_manifest(tmp_path / "m.txt", list(reversed(pairs))) == first

def test_blind_key_matches_order():
    sample = [Pair(i, f"日{i}", f"한{i}") for i in range(30)]
    md, key = make_blind(sample, [f"A{i}" for i in range(30)], [f"B{i}" for i in range(30)], n=20)
    assert len(key) == 20 and set(key) <= {"a", "b"}
    assert "A" not in md.split("\n")[0]   # 첫 줄(제목)에 어느 쪽인지 안 드러남
```

(`pick_sample`은 `load_or_make_manifest` 안에서 쓰이므로 따로 테스트하지 않는다. 300개보다 적으면 있는 만큼.)

- [ ] **Step 2: 실패 확인** — `.venv\Scripts\python -m pytest tests/test_translation_eval.py -q` → ImportError.

- [ ] **Step 3: 구현 `main()`** — 순서:
  1. `load_pairs(HERE/"data"/"tatoeba")` → `load_or_make_manifest(HERE/"translation_manifest.txt", …)`.
  2. DeepL: `load_config`(SystemExit 없이 쓰려면 Task 6 이후의 `load_config` 사용 — Task 6을 먼저 하지 않았다면 `json`으로 `config.json`의 `deepl_api_key`/환경변수 `DEEPL_API_KEY`를 직접 읽는다). 키 없으면 DeepL 행을 건너뛰고 "DeepL 기준선 없음" 출력. 있으면 `Translator(key)`로 `measure` (맥락 없음).
  3. `Recognizer("large-v3")`를 먼저 올려 둔다(실제 앱 상황). `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`로 MB를 읽는 `_gpu_mb() -> tuple[int,int]`.
  4. 후보마다: 로드 → 한 문장 워밍업 → `measure` → `free_mb = total - used` → `del` + `gc.collect()`. 로드 실패(저장소 문제)면 그 행에 `error`를 남기고 다음 후보.
  5. `choose` 결과와 함께 `translation_results.json` / `translation_results.md` 작성(열: 후보, 저장소, 라이선스, chrF, DeepL과 차이, 중앙값 시간, 늘어난 메모리 MB, 남은 메모리 MB). 하단에 문장 수, GPU 이름, 날짜, 한계(문장 독립이라 맥락 효과 미측정 / 정답 하나뿐 / 시간은 Whisper를 올린 상태에서 번역만 잰 값).
  6. 고른 모델과 DeepL로 `make_blind` → `evaluation/out/blind.md`, 키는 `evaluation/out/blind_key.json`. 모든 후보 출력은 `evaluation/out/translation_<이름>.txt`.
  - `measure`는 `translator.translate(p.ja, "ja", "ko")`를 문장마다 `time.perf_counter()`로 잰다.

- [ ] **Step 4: 통과 확인** — `.venv\Scripts\python -m pytest -q` → 전체 PASS (기존 52개 + 새 테스트; tk 오버레이 테스트가 간헐적으로 TclError면 재실행).

---

### Task 5: 평가 실행과 모델 선택 (사용자 참여)

**Files:**
- Create (생성됨): `evaluation/translation_manifest.txt`, `evaluation/translation_results.md`, `evaluation/translation_results.json`

- [ ] **Step 1: 다운로드 허락 받기** — 사용자에게 알린다: Tatoeba 3개 파일 약 3.6MB, 모델 5개(0.6 + 0.6 + 1.7 + 1.4 + 4.0 ≈ 8.4GB, `~/.cache/huggingface`에 저장), DeepL 기준선에 키 사용 약 1만 자. 번역기 앱은 꺼 달라고 요청(GPU 메모리 측정이 섞이지 않게). 허락 전에는 실행하지 않는다.
- [ ] **Step 2: 실행** — `.venv\Scripts\python -m evaluation.translation_eval` (백그라운드, 수십 분). 기대: 후보 5행 + DeepL 행이 있는 `translation_results.md`.
- [ ] **Step 3: 사람 판정** — `evaluation/out/blind.md`의 20문장을 대화창에 보여주고 사용자가 문장마다 1/2를 고른다. `blind_key.json`으로 집계(고른 모델 몇 번 / DeepL 몇 번). DeepL이 16 이상이면 결과를 보여주고 다음 후보로 갈지 사용자와 정한다.
- [ ] **Step 4: 결정 기록** — 고른 저장소 이름을 Task 6의 상수로 넘긴다. `choose`가 `None`이면 멈추고 사용자에게 결과를 보여준다.

---

### Task 6: 앱 연결

**Files:**
- Modify: `app.py` (`load_config`, `boot`), `translate.py` (상수), `requirements.txt`
- Test: `tests/test_config.py`, `tests/test_app_translator.py` (새 파일)

**Interfaces:**
- Consumes: `LocalTranslator` (Task 3), Task 5에서 고른 저장소.
- Produces:
  - `translate.LOCAL_MODEL: str` — 고른 저장소 이름.
  - `app.make_translator(cfg: dict)` — 키가 있으면 `(Translator(key), "DeepL")`, 없으면 `(LocalTranslator(LOCAL_MODEL), tr.label)`. 키가 없고 `(listen_lang, my_lang) != ("ja", "ko")`이면 `RuntimeError("이 언어 조합은 DeepL 키가 필요합니다 (config.json의 deepl_api_key)")`.

- [ ] **Step 1: 실패하는 테스트 작성**
  - `tests/test_config.py`: 기존 `test_missing_key_raises_clear_error`를 `test_missing_key_is_allowed`로 바꾼다 — 키 없이 `load_config`가 `deepl_api_key == ""`인 설정을 돌려줌.
  - `tests/test_app_translator.py`:

```python
def test_key_uses_deepl(monkeypatch):
    monkeypatch.setattr(app, "Translator", lambda key: ("deepl", key))
    tr, label = app.make_translator({"deepl_api_key": "k", "listen_lang": "ja", "my_lang": "ko"})
    assert tr == ("deepl", "k") and label == "DeepL"

def test_no_key_uses_local(monkeypatch):
    monkeypatch.setattr(app, "LocalTranslator", lambda repo: SimpleNamespace(label=f"로컬({repo})"))
    tr, label = app.make_translator({"deepl_api_key": "", "listen_lang": "ja", "my_lang": "ko"})
    assert label.startswith("로컬(")

def test_no_key_other_langs_refused():
    with pytest.raises(RuntimeError, match="DeepL 키"):
        app.make_translator({"deepl_api_key": "", "listen_lang": "en", "my_lang": "ko"})

def test_download_failure_becomes_error(monkeypatch):
    def boom(repo): raise OSError("offline")
    monkeypatch.setattr(app, "LocalTranslator", boom)
    with pytest.raises(OSError):   # boot()의 기존 try/except가 "시작 실패: …" 줄로 바꾼다
        app.make_translator({"deepl_api_key": "", "listen_lang": "ja", "my_lang": "ko"})
```

  `app.py` 상단에서 `from translate import LocalTranslator, Translator`를 하면 monkeypatch가 먹는다. 무거운 import(ctranslate2 등)는 `LocalTranslator._load()` 안에서만 하도록 Task 3에서 지켜졌는지 확인 — `import app`이 GPU 라이브러리를 불러오면 안 된다.

- [ ] **Step 2: 실패 확인** — `.venv\Scripts\python -m pytest tests/test_config.py tests/test_app_translator.py -q` → 실패.

- [ ] **Step 3: 구현**
  - `load_config`: 키 없을 때 `SystemExit` 제거.
  - `boot()`: 키가 없으면 먼저 `put(Line("in", "번역 모델 준비 중 (처음 한 번은 받느라 몇 분 걸려요)..."))`, `state["tr"], label = make_translator(cfg)`, 준비 완료 줄을 `f"준비됨 — 번역: {label} — {edit_key}: 창 옮기기 모드"`로.
  - `translate.LOCAL_MODEL = "<Task 5에서 고른 저장소>"`.
  - `requirements.txt`: 앱이 직접 import하게 된 `ctranslate2`, `tokenizers`, `huggingface_hub` 추가(이미 설치된 버전이라 새 다운로드 없음). `deepl` 줄에 `# 선택: 키가 있을 때만 사용` 주석.

- [ ] **Step 4: 통과 확인** — `.venv\Scripts\python -m pytest -q` → 전체 PASS.

- [ ] **Step 5: 실제 앱 확인** — 사용자에게 `config.json`의 키를 잠시 비우거나(또는 환경변수 없이 키 없는 사본 설정으로) 앱을 켜 달라고 하고, 자막 창에 "번역: 로컬(…)"과 일본어 영상 번역이 뜨는지 확인. 키를 다시 넣었을 때 "번역: DeepL"로 돌아오는지도 확인. 키 값은 사용자가 직접 편집한다.

---

### Task 7: 문서

**Files:**
- Modify: `README.md`, `docs/decisions.md`, `.gitignore`(필요 시)

- [ ] **Step 1: README**
  - 설치: DeepL 키를 "선택"으로. 키 없이 실행하면 첫 실행 때 번역 모델(크기 명시)을 자동으로 받는다는 문장.
  - "번역 평가" 절: `translation_results.md` 표를 옮기고, DeepL과의 차이·사람 판정 결과(n/20)를 숫자로. 재현 명령 `python -m evaluation.translation_eval`. 한계 3줄.
  - 라이선스 절: 고른 모델의 라이선스(NLLB면 CC BY-NC 4.0 — 비상업), Tatoeba CC BY 2.0 FR 출처 표기.
- [ ] **Step 2: decisions.md** — `## 11. 왜 이 로컬 번역 모델인가?` 항목: 문제(키 없이 쓰기), 근거([공개 평가] 표 요약, 사람 판정), 선택과 고르는 규칙, 대안(웹 번역 기각 이유, 7B 이상 메모리), 한계(맥락 3문장 효과 미측정). 기존 형식([공개 평가]/[판단] 태그) 그대로.
- [ ] **Step 3: 확인** — `git status`에 `evaluation/data/`, `evaluation/out/`, `config.json`, 모델 파일이 나오지 않는지. `git grep -n "deepl_api_key\": \"[^\"]"`가 아무것도 찾지 않는지(키 유출 검사).
