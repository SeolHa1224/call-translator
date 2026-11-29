# 포트폴리오화 + 재현 가능한 인식 평가 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** ReazonSpeech tiny로 만든 긴 음성 스트림에 앱의 실제 자르기·인식 코드를 흘려 5개 조건의 CER을 재고, 그 결과를 중심으로 저장소를 포트폴리오로 정리한다.

**Architecture:** 평가 코드는 `evaluation/` 패키지(앱 코드를 import만 함). 앱 쪽 변경은 두 가지뿐: `pipeline.recognize()` 분리, `Recognizer(beam_size=)` 인자. 옛 RMS 자르기는 `evaluation/baseline_rms.py`에 기준선으로만 둔다.

**Tech Stack:** Python 3.12, faster-whisper, numpy, huggingface_hub, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-portfolio-eval-design.md`

## Global Constraints

- 실행은 `call-translator\` 폴더에서 `.venv\Scripts\python -m pytest -q` / `.venv\Scripts\python -m evaluation.run_eval`. pip은 `.venv\Scripts\python -m pip`.
- 폴더 이름은 스펙의 `eval/` 대신 `evaluation/` (파이썬 내장 `eval`과 이름 충돌 회피). 경로 설명은 그에 맞게 읽는다.
- `config.json`, `debug/`, ReazonSpeech 오디오·정답 문장, 인식 결과 원문은 저장소에 넣지 않는다. `evaluation/data/`, `evaluation/out/`은 gitignore.
- 새 의존성 금지(편집거리 직접 구현). `huggingface_hub`만 requirements에 명시(이미 설치됨).
- 원격 `reazonspeech.py`는 실행하지 않는다(읽기만). tar 풀기는 `filter="data"`.
- 다운로드(ReazonSpeech tiny 약 600MB)는 사용자 허락 후. Hugging Face 로그인·약관 동의는 사용자가 직접.
- git 커밋·GitHub 업로드는 사용자가 요청할 때만 — 이 계획의 태스크에는 커밋 단계가 없다.
- 표본: 고정 시드 0, 연속 30문장 × 10묶음 = 300문장. 틈: 30% 0.1–0.4초 / 50% 0.4–1.0초 / 20% 1.0–2.0초. 청크 0.1초.
- 비교 5행: 출발점(RMS, large-v3-turbo, beam 1) / A(RMS, turbo, 5) / B(RMS, large-v3, 5) / C(VAD, turbo, 5) / D(VAD, large-v3, 5). RMS = `silence_rms=0.01, min_silence_s=0.6, max_utterance_s=4.0`, VAD = `split_speech` 기본값(max 8.0).
- 나쁜 결과도 그대로 싣는다.

## Review Focus

- 한 스트림에서 조각이 전부 버려지거나 0개 → CER은 그 스트림 정답 전체가 누락으로 계산돼야 하고, 0 나누기·크래시 없음 (Task 3, 5 테스트).
- 정답이 정규화 후 빈 문자열(문장부호만) → 전체 CER 계산이 죽지 않음 (Task 3 테스트).
- 전각/반각 차이(ＡＢＣ/ABC, ｶﾀｶﾅ/カタカナ) → 정규화로 같은 글자 (Task 3 테스트).
- 로그인·약관 동의 안 된 상태에서 데이터 받기 → 무엇을 하라는 한국어 안내와 함께 종료, 트레이스백 덤프 아님 (Task 4 테스트).
- 다시 돌리면 같은 문장 선택 → 이미 있는 `manifest.txt`를 재사용, 새로 뽑지 않음 (Task 5 테스트).
- (운영) 8GB VRAM: 두 모델을 동시에 올리지 않는다 — 모델별로 묶어 돌리고 사이에 해제 (Task 5 구현 지시).

---

### Task 1: 앱 쪽 최소 변경 — `recognize()` 분리와 beam 인자

**Files:**
- Modify: `pipeline.py` (`handle_incoming`)
- Modify: `asr.py` (`Recognizer.__init__`, `transcribe`)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces: `pipeline.recognize(audio, recognizer, listen_lang: str = "ja") -> Transcript | None` — `recognizer.transcribe(audio, language=None)` 후 `is_noise(t) or t.language != listen_lang`이면 None.
- Produces: `asr.Recognizer(model: str = "large-v3", beam_size: int = 5)` — `transcribe`가 `self.beam_size` 사용. 기존 beam 주석은 유지.

- [ ] **Step 1: 실패하는 테스트 추가** (`tests/test_pipeline.py`, 기존 `FakeRec`/`T` 재사용)

```python
from pipeline import recognize

def test_recognize_keeps_japanese_and_asks_autodetect():
    rec = FakeRec(T("右から来てる"))
    assert recognize(b"", rec).text == "右から来てる"
    assert rec.lang_arg is None

def test_recognize_drops_other_language_and_noise():
    assert recognize(b"", FakeRec(T("오른쪽", lang="ko"))) is None
    assert recognize(b"", FakeRec(T("ご視聴ありがとうございました"))) is None
```

- [ ] **Step 2: 실행해서 실패 확인** — `.venv\Scripts\python -m pytest tests/test_pipeline.py -q` → ImportError(recognize).
- [ ] **Step 3: 구현** — `recognize` 추가, `handle_incoming`은 `t = recognize(...)`; None이면 None 반환, 나머지(번역·오류 처리) 그대로. "확률 컷 없음" 주석은 `recognize`로 옮긴다. `Recognizer`에 `beam_size` 인자.
- [ ] **Step 4: 전체 테스트** — `.venv\Scripts\python -m pytest -q` → 기존 23개 + 2개 모두 PASS.

---

### Task 2: 옛 RMS 자르기 기준선

**Files:**
- Create: `evaluation/__init__.py` (빈 파일), `evaluation/baseline_rms.py`
- Test: `tests/test_baseline_rms.py`

**Interfaces:**
- Consumes: `audio.MIN_UTTERANCE_S`
- Produces: `evaluation.baseline_rms.split_utterances(chunks, sample_rate=16000, silence_rms=0.01, min_silence_s=0.6, max_utterance_s=4.0) -> Iterator[np.ndarray]`

- [ ] **Step 1: 테스트 작성** — 0.1초 청크 헬퍼로:

```python
def test_two_utterances_split_on_silence():   # tone 1.0s + silence 1.0s + tone 1.0s + silence 1.0s
    assert [round(len(u) / SR, 1) for u in split_utterances(chunked(audio))] == [1.0, 1.0]

def test_long_speech_force_cut_at_4s():       # tone 9.0s
    assert [round(len(u) / SR, 1) for u in split_utterances(chunked(tone(9)))] == [4.0, 4.0, 1.0]

def test_silence_only_yields_nothing():
    assert list(split_utterances(chunked(silence(3)))) == []
```

(`tone(s)` = 진폭 0.1 사인파, `silence(s)` = 0.)

- [ ] **Step 2: 실패 확인** — `.venv\Scripts\python -m pytest tests/test_baseline_rms.py -q` → ImportError.
- [ ] **Step 3: 구현** — 스펙 부록 A의 코드를 **그대로** 옮긴다(기본값 `max_utterance_s=4.0`). 모듈 docstring 한 줄: "앱에서 지운 옛 자르기. 평가 기준선 전용."
- [ ] **Step 4: PASS 확인.**

---

### Task 3: CER 지표

**Files:**
- Create: `evaluation/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces: `normalize(text: str) -> str` (NFKC → 유니코드 범주 P*·Z* 문자 제거, 개행·탭도 제거), `edit_distance(a: str, b: str) -> int` (레벤슈타인, 한 줄 DP), `cer(refs: list[str], hyps: list[str]) -> float` = Σ edit_distance(norm(r), norm(h)) / Σ len(norm(r)); 분모 0이면 0.0.

- [ ] **Step 1: 테스트**

```python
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
```

- [ ] **Step 2: 실패 확인 → Step 3: 구현 → Step 4: PASS** (`tests/test_metrics.py`).

---

### Task 4: ReazonSpeech tiny 받기·읽기 (사용자 참여 필요)

**Files:**
- Create: `evaluation/reazon.py`
- Modify: `requirements.txt` (`huggingface_hub` 추가), `.gitignore` (`evaluation/data/`, `evaluation/out/`)
- Test: `tests/test_reazon.py`

**Interfaces:**
- Produces: `load_tiny(data_dir: Path) -> list[Utt]`, `Utt = NamedTuple(name: str, audio: np.ndarray /* float32 16kHz mono */, text: str)`, **name 순서로 정렬**. 데이터가 없으면 `download_tiny(data_dir)`를 부른다.
- Produces: `class DataAccessError(RuntimeError)` — 로그인/약관 문제 시 메시지: `"ReazonSpeech 접근 불가: huggingface.co에서 데이터셋 약관에 동의하고 'hf auth login'을 실행하세요."`

- [ ] **Step 0 (사람): 사용자 확인** — 사용자가 Hugging Face 가입·약관 동의·`hf auth login`을 마쳤는지 묻는다. 안 됐으면 여기서 멈추고 Task 5의 단위 테스트 부분까지 먼저 진행.
- [ ] **Step 1: 원격 로딩 스크립트 읽기(실행 금지)** — `huggingface_hub.hf_hub_download("reazon-research/reazonspeech", "reazonspeech.py", repo_type="dataset")`로 받아 **읽기만** 해서 tiny 오디오·정답 파일의 위치·형식·크기를 확인. 결과(파일 경로, 크기, 정답 형식)를 사용자에게 보고하고 **다운로드 허락**을 받는다.
- [ ] **Step 2: 테스트** — 네트워크 없이:

```python
def test_gated_error_becomes_friendly(monkeypatch, tmp_path):
    # hf_hub_download가 GatedRepoError(또는 401 HfHubHTTPError)를 던지게 monkeypatch
    with pytest.raises(DataAccessError, match="hf auth login"):
        reazon.download_tiny(tmp_path)

def test_load_tiny_reads_local_files_sorted(tmp_path):
    # Step 1에서 확인한 형식대로 tmp_path에 가짜 정답 파일 + 0.5초 flac 2개를 순서 뒤집어 만들고
    utts = reazon.load_tiny(tmp_path)
    assert [u.name for u in utts] == sorted(u.name for u in utts)
    assert utts[0].audio.dtype == np.float32 and utts[0].text
```

- [ ] **Step 3: 구현** — `download_tiny`: `hf_hub_download`로 Step 1의 파일들을 `data_dir`에 받고, tar면 별도 하위 폴더에 `tarfile.open(...).extractall(dest, filter="data")`. GatedRepoError/401 → `DataAccessError`. 오디오 디코딩은 이미 검증된 방식인 `av` + `AudioResampler(format="flt", layout="mono", rate=16000)` 사용(`faster_whisper.decode_audio`는 이 환경의 PyAV와 안 맞음).
- [ ] **Step 4: PASS 확인 후 실제 다운로드 1회** — `.venv\Scripts\python -c "from pathlib import Path; from evaluation.reazon import load_tiny; u=load_tiny(Path('evaluation/data')); print(len(u), u[0].name, sum(len(x.audio) for x in u)/16000/3600)"` → 문장 수, 첫 이름, 약 8.5(시간) 출력.

---

### Task 5: 스트림 만들기와 평가 실행기

**Files:**
- Create: `evaluation/streams.py`, `evaluation/run_eval.py`
- Test: `tests/test_streams.py`, `tests/test_run_eval.py`

**Interfaces:**
- Consumes: `pipeline.recognize`, `asr.Recognizer(model, beam_size)`, `audio.split_speech`, `evaluation.baseline_rms.split_utterances`, `evaluation.metrics.cer`, `evaluation.reazon.load_tiny / Utt`
- Produces (`streams.py`):
  - `pick_blocks(n_total: int, n_blocks: int = 10, block_len: int = 30, seed: int = 0) -> list[range]` — 서로 겹치지 않는 연속 구간, 시작 위치 정렬.
  - `draw_gap(rng: np.random.Generator) -> float` — 버킷 확률 0.3/0.5/0.2, 각 버킷 안에서 균등.
  - `build_stream(utts: list[Utt], rng, sr: int = 16000) -> tuple[np.ndarray, str]` — 문장 사이(마지막 뒤 포함)에 `draw_gap` 무음, 앞에 0.5초 무음. 정답은 text 이어붙임.
  - `chunked(audio: np.ndarray, sr: int = 16000, block_s: float = 0.1) -> Iterator[np.ndarray]`
- Produces (`run_eval.py`):
  - `CONFIGS: list[Config]`, `Config = NamedTuple(name, splitter: "rms"|"vad", model: str, beam: int)` — 글로벌 제약의 5행, 모델명 `"large-v3-turbo"`, `"large-v3"`.
  - `run_config(streams: list[tuple[np.ndarray, str]], split, recognizer, max_s: float, sr=16000) -> dict` — 키: `cer, segments, forced, dropped, rtf, hyps`(스트림별 인식문 리스트). `forced` = 조각 길이 ≥ `(max_s - 0.15) * sr`. `rtf` = 인식+자르기 경과시간 / 전체 오디오 초.
  - `load_or_make_manifest(path: Path, utts: list[Utt]) -> list[list[str]]` — 파일 있으면 읽고(빈 줄로 묶음 구분, 한 줄에 name 하나), 없으면 `pick_blocks`로 만들어 저장.
  - `main()` — manifest → 스트림(시드 0의 rng 하나로 묶음 순서대로) → **모델별로 묶어** 실행(같은 Recognizer로 해당 행들 처리 후 `del` + `gc.collect()`), 결과를 `evaluation/results.json`, `evaluation/results.md`(행 순서 = CONFIGS, 열: 조건 | 자르기 | 모델 | beam | CER | 조각 | 강제 잘림 | 버려짐 | RTF, 하단에 환경(GPU, 날짜)과 스펙의 "알려진 한계" 3줄), 스트림별 인식문은 `evaluation/out/<행이름>.txt`.

- [ ] **Step 1: streams 테스트**

```python
def test_pick_blocks_disjoint_contiguous_deterministic():
    b = pick_blocks(1000)
    assert len(b) == 10 and all(len(r) == 30 for r in b)
    assert all(b[i].stop <= b[i + 1].start for i in range(9))
    assert b == pick_blocks(1000)

def test_draw_gap_bucket_ratios():
    rng = np.random.default_rng(1)
    g = np.array([draw_gap(rng) for _ in range(5000)])
    assert 0.1 <= g.min() and g.max() <= 2.0
    assert abs((g < 0.4).mean() - 0.3) < 0.03 and abs((g >= 1.0).mean() - 0.2) < 0.03

def test_build_stream_concats_audio_and_text():
    u = [Utt("a", np.ones(16000, np.float32), "あ"), Utt("b", np.ones(8000, np.float32), "い")]
    audio, ref = build_stream(u, np.random.default_rng(0))
    assert ref == "あい" and audio.sum() == 24000 and len(audio) > 24000 + 0.5 * 16000

def test_chunked_sizes():
    assert [len(c) for c in chunked(np.zeros(2500, np.float32))] == [1600, 900]
```

- [ ] **Step 2: 실패 확인 → Step 3: `streams.py` 구현 → Step 4: PASS.**
- [ ] **Step 5: run_eval 테스트** (GPU 없이 가짜 Recognizer: 길이에 따라 Transcript를 돌려줌)

```python
def test_run_config_counts_and_cer():
    # 조각 3개를 내는 가짜 split, 그중 1개는 비일본어 Transcript → dropped == 1, segments == 3
    r = run_config([(np.zeros(16000 * 10, np.float32), "あいう")], fake_split, FakeRec(...), max_s=4.0)
    assert r["segments"] == 3 and r["dropped"] == 1 and 0.0 <= r["cer"] <= 1.0 and r["rtf"] > 0

def test_run_config_all_dropped_gives_cer_one():
    r = run_config([(np.zeros(16000, np.float32), "今日")], lambda chunks: iter([]), FakeRec(None), max_s=4.0)
    assert r["cer"] == 1.0 and r["segments"] == 0

def test_forced_cut_counted():
    # 4.0초 조각 하나를 내는 가짜 split → forced == 1

def test_manifest_reused_not_resampled(tmp_path):
    utts = [Utt(f"{i:04d}", np.zeros(1, np.float32), "あ") for i in range(400)]
    p = tmp_path / "manifest.txt"
    first = load_or_make_manifest(p, utts)
    p.write_text("0001\n0002\n\n0003\n", encoding="utf-8")
    assert load_or_make_manifest(p, utts) == [["0001", "0002"], ["0003"]]
    assert len(first) == 10 and len(first[0]) == 30
```

- [ ] **Step 6: 실패 확인 → Step 7: `run_eval.py` 구현 → Step 8: 전체 테스트 PASS** (`.venv\Scripts\python -m pytest -q`).

---

### Task 6: 실제 평가 실행 (GPU, Task 4 데이터 필요)

**Files:**
- Create(생성물): `evaluation/manifest.txt`, `evaluation/results.md`, `evaluation/results.json`

- [ ] **Step 1: 사용자의 번역기 앱을 끄라고 안내**(VRAM 경쟁 방지). 확인 후 진행.
- [ ] **Step 2: 실행** — `.venv\Scripts\python -m evaluation.run_eval` (백그라운드, 수십 분 예상). 기대: 5행 모두 채워진 `results.md`.
- [ ] **Step 3: 건전성 확인** — (a) 출발점/A행의 강제 잘림 비율이 D행보다 높은지, (b) CER이 0.0이나 1.0에 붙어 있지 않은지, (c) `evaluation/out/D.txt`에서 인식문 몇 줄을 정답과 눈으로 비교. 이상하면 원인을 찾아 고치고 다시 돌린다 — 조건을 바꿔 숫자를 고르지 않는다.
- [ ] **Step 4: 결과를 사용자에게 표로 보고.** 예상과 다르면(예: D가 최선이 아님) 그대로 말한다.

---

### Task 7: 포트폴리오 문서

**Files:**
- Rewrite: `README.md`
- Create: `docs/decisions.md`, `LICENSE` (MIT, 연도 2026, 저작권자 이름은 사용자에게 물어서 — 비워두지 말 것)
- Delete: `docs/superpowers/specs/2026-11-29-call-translator-design.md`, `docs/superpowers/plans/2026-11-29-call-translator.md`

- [ ] **Step 1: README** — 스펙 "README 구조" 순서대로. 수치는 `evaluation/results.md`(공개)와 스펙 부록 B(비공개 녹음, 그렇게 명시)에서만 인용. mermaid 구조도: 루프백 캡처 → prefetch 스레드 → Silero VAD 자르기 → Whisper large-v3 → 언어 필터(ja만) → DeepL(직전 3문장 맥락) → 클릭 통과 자막 창. "평가 재현" 절: 약관 동의 → `hf auth login` → `python -m evaluation.run_eval`. 데모 GIF 자리는 `<!-- TODO: 데모 GIF -->`로 남기고 사용자에게 녹화 요청. 기존 설치·사용·VB-Cable 내용은 유지.
- [ ] **Step 2: `docs/decisions.md`** — "왜 X인가?" 질문-답 6개 이상(스펙 목록). 각 답은 3–5줄, 근거 수치 또는 "판단/정성 관찰" 표시, 대안과 그 대안을 버린 이유 포함.
- [ ] **Step 3: 낡은 문서 2개 삭제, LICENSE 작성.**
- [ ] **Step 4: 확인** — README의 모든 숫자가 results.md 또는 스펙 부록 B에 있는지 대조(grep으로 숫자 하나씩). 테스트 전체 PASS.

---

### Task 8: 공개 준비 점검 (커밋 없음)

- [ ] **Step 1: `git init`** (`call-translator\`에서), `git status --ignored`로 `config.json`, `debug/`, `.venv/`, `evaluation/data/`, `evaluation/out/`이 ignored로 나오는지 확인.
- [ ] **Step 2: 비밀 검사** — 추적 대상 파일에서 `:fx`, `deepl_api_key": "` 뒤 비어 있지 않은 값, `.wav`/`.mp4`/`.flac` 파일 검색 → 0건이어야 함.
- [ ] **Step 3: 사용자에게 보고** — 첫 커밋과 GitHub 업로드 여부를 묻는다(요청 시에만 진행).

### Task 9: 면접 대비 훑기 (대화)

- [ ] 사용자와 `docs/decisions.md`를 한 항목씩 짚으며 코드 위치(`file:line`)와 함께 설명하고, 사용자가 자기 말로 다시 설명해 보게 한다.
