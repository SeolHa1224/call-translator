# NLLB-600M 대화체 파인튜닝 — 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** OpenSubtitles ja–ko로 NLLB-600M을 추가 학습하고, 학습 전에 고정한 규칙으로 채택 여부를 정하고, 채택되면 토큰 없이 받을 수 있게 배포한다.

**Architecture:** 데이터 정제(`training/prepare_data.py`, 순수 파이썬 — 앱 `.venv`에서 테스트)와 학습·변환(`training/train.py`, `training/convert.py` — OneDrive 밖 학습용 venv)을 나눈다. 앱 쪽은 `LocalTranslator`가 로컬 폴더와 `zip 주소 + SHA-256`을 모델 출처로 받게 늘리고, 평가는 `translation_eval`에 후보 추가 옵션과 채택 규칙 `adopt()`를 더한다.

**Tech Stack:** 앱: Python 3.12, ctranslate2 4.9.1, tokenizers, pytest. 학습: torch(CUDA), transformers 4.x, accelerate, sentencepiece, ctranslate2 4.9.1.

**Spec:** `docs/superpowers/specs/2026-11-30-nllb-finetune-design.md`

## Global Constraints

- 앱 `.venv`와 `requirements.txt`에 torch·transformers를 넣지 않는다. 학습 의존성은 `requirements-train.txt`.
- 학습 작업 폴더 `%USERPROFILE%/call-translator-train/` (OneDrive 밖): `venv/`, `hf_home/`(HF_HOME), `data/`, `out/`.
- 학습용 venv의 `ctranslate2==4.9.1`(앱과 같게), `transformers`는 4.x로 고정.
- 데이터 원문·체크포인트·모델 파일은 커밋 금지. 커밋하는 건 코드, 통계(`evaluation/finetune_data_stats.md`), 평가 결과.
- 평가 누설 금지: Tatoeba 전체 일본어 문장과 정규화 키가 같은 쌍은 학습·개발 데이터에서 제거.
- Tatoeba 점수는 최종 모델에 한 번만 잰다. 재학습은 충돌·메모리 부족·발산(개발용 chrF < 원본)일 때만, 개발용 쌍만 보고.
- 채택 규칙: 같은 평가 실행에서 Tatoeba chrF ≥ 기존 + 2.0, 문장당 시간 중앙값 ≤ 기존 × 1.2, 추가 메모리 ≤ 기존 × 1.2. 통과 시 블라인드 20문장(새 vs 기존 NLLB)에서 새 모델의 패 > 승이면 불채택.
- 다운로드(OpenSubtitles 약 32MB, 원본 모델 약 2.5GB, 학습 도구 약 3GB)·학습 시작·Release 업로드는 사용자 허락/행동 후에만. 커밋·푸시는 요청 시에만.
- 실행: `.venv\Scripts\python -m pytest -q`.

## Review Focus

1. zip 받기가 중간에 끊김 → 반쪽 파일을 완성본으로 쓰지 않음 (Task 2 `test_partial_download_not_used`).
2. 받은 zip의 해시가 다름 → 지우고 "모델 파일이 손상됨" 오류, 다음 실행에서 다시 받음 (Task 2 `test_hash_mismatch_deletes_and_raises`).
3. 누설 키: 전각·반각, 공백, 문장부호만 다른 같은 문장 → 같은 키로 잡혀 제거 (Task 1 `test_leak_key_ignores_width_space_punct`).
4. 한 줄에 두 화자 대사(`- 行こう - うん`) → 대사 기호 제거, 비율 검사로 어긋난 쌍 제거 (Task 1 `test_dialogue_dashes_removed`).
5. `LOCALAPPDATA`가 없는 환경 → 홈 폴더 아래로 대체 (Task 2 `test_cache_dir_fallback`).

---

### Task 1: 데이터 정제

**Files:**
- Create: `training/__init__.py`(빈 파일), `training/prepare_data.py`
- Test: `tests/test_prepare_data.py`

**Interfaces:**
- Consumes: `evaluation.tatoeba.load_pairs(data_dir) -> list[Pair]`(일본어 원문 모으기용으로 `jpn_sentences.tsv.bz2` 전체를 읽는 `all_japanese(data_dir) -> list[str]`를 `evaluation/tatoeba.py`에 추가)
- Produces:
  - `clean_line(s: str) -> str`
  - `keep_pair(ja: str, ko: str) -> bool`
  - `leak_key(ja: str) -> str`
  - `filter_pairs(pairs: Iterable[tuple[str, str]], blocked: set[str]) -> tuple[list[tuple[str, str]], dict[str, int]]` — 통계 키: `"raw"`, `"after_clean"`, `"after_script"`, `"after_length"`, `"after_dedup"`, `"after_leak"`
  - `split(kept, n_dev=2000, n_train=300000, seed=0) -> tuple[list, list]` — (train, dev)
  - `main()` — 실행: `.venv\Scripts\python -m training.prepare_data --out %USERPROFILE%/call-translator-train/data`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_dialogue_dashes_removed():
    assert clean_line("- 行こう - うん") == "行こう うん"
    assert clean_line("♪ 歌 ♪") == "歌"
    assert clean_line("（銃声）伏せろ！") == "伏せろ！"

def test_keep_pair_scripts_and_lengths():
    assert keep_pair("右に敵がいる", "오른쪽에 적이 있어")
    assert not keep_pair("OK", "오케이")            # 일본어 쪽에 가나·한자 없음
    assert not keep_pair("右に敵がいる", "right")     # 한국어 쪽에 한글 없음
    assert not keep_pair("右", "오른쪽")              # 일본어 2자 미만
    assert not keep_pair("右に敵がいる", "오" * 60)   # 비율 3.0 초과

def test_leak_key_ignores_width_space_punct():
    assert leak_key("今日は、暑い！") == leak_key("今日は暑い")
    assert leak_key("ＡＢＣです。") == leak_key("ABC です")

def test_filter_removes_leaks_and_duplicates():
    pairs = [("今日は暑い。", "오늘은 덥다."), ("今日は暑い。", "오늘 덥네."), ("右に敵がいる", "오른쪽에 적")]
    kept, stats = filter_pairs(pairs, blocked={leak_key("右に敵がいる")})
    assert kept == [("今日は暑い。", "오늘은 덥다.")]
    assert stats["raw"] == 3 and stats["after_dedup"] == 2 and stats["after_leak"] == 1

def test_split_is_deterministic_and_disjoint():
    kept = [(f"日本語{i}", f"한국어{i}") for i in range(100)]
    tr1, dev1 = split(kept, n_dev=10, n_train=50, seed=0)
    tr2, dev2 = split(kept, n_dev=10, n_train=50, seed=0)
    assert (tr1, dev1) == (tr2, dev2) and len(dev1) == 10 and len(tr1) == 50
    assert not set(tr1) & set(dev1)
```

- [ ] **Step 2: 실패 확인** — `.venv\Scripts\python -m pytest tests/test_prepare_data.py -q` → ImportError.
- [ ] **Step 3: 구현**
  - `clean_line`: 줄 앞·중간의 대사 기호 `-`/`‐`/`–`(공백 앞뒤), `♪`, 전각·반각 괄호로 감싼 효과음 설명 제거, 공백 하나로 모음, strip.
  - `keep_pair`: 일본어에 가나(U+3040–30FF) 또는 한자(U+4E00–9FFF) 있음, 한국어에 한글(U+AC00–D7A3) 있음, 일본어 2~80자, 한국어 1~100자, 비율 len(ko)/len(ja) 0.3~3.0.
  - `leak_key`: NFKC → 유니코드 범주 P*, Z*, Cc 제거 (`evaluation.metrics.normalize`를 그대로 쓴다).
  - `filter_pairs`: 스펙 순서(정리 → 문자 → 길이 → 같은 일본어 첫 쌍만 → 누설). 통계는 각 단계 뒤 남은 수.
  - `split`: `random.Random(seed).shuffle` 사본에서 앞 n_dev가 dev, 다음 n_train이 train.
  - `main`: `--out` 폴더에 zip(`https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/moses/ja-ko.txt.zip`)을 `.part`로 받아 rename(이미 있으면 건너뜀), zip 안의 `*.ja`/`*.ko` 두 파일을 줄 단위로 짝지음, `blocked = {leak_key(s) for s in all_japanese(evaluation/data/tatoeba)}`, `train.jsonl`/`dev.jsonl`(`{"ja":…,"ko":…}`) 쓰기, `evaluation/finetune_data_stats.md`에 단계별 표 + 출처 표기(OPUS OpenSubtitles v2024, Lison & Tiedemann 2016) 쓰기.
- [ ] **Step 4: 통과 확인** — 같은 명령 → PASS. 전체 `.venv\Scripts\python -m pytest -q` PASS.

---

### Task 2: 모델 출처 — 로컬 폴더, zip 주소 + SHA-256

**Files:**
- Modify: `translate.py` (`LocalTranslator._setup`, `_load`)
- Test: `tests/test_translate.py`

**Interfaces:**
- Produces:
  - 모델 문자열 세 형식: `"저장소@커밋"`(지금), 존재하는 로컬 폴더 경로, `"https://…/x.zip#sha256=<64자 hex>"`.
  - `fetch_zip(url: str, sha256: str, cache_dir: Path) -> Path` — 풀린 모델 폴더 경로. `url`은 `file://`도 받는다(테스트용).
  - `model_cache_dir() -> Path` — `%LOCALAPPDATA%/call-translator/models`, 없으면 `~/.call-translator/models`.
  - `ModelFileError(RuntimeError)` — 메시지 `"모델 파일이 손상됨 (해시 불일치): …"`.
  - `label`은 형식과 상관없이 모델 이름(zip이면 파일 이름에서 `.zip` 뺀 것, 폴더면 폴더 이름).

- [ ] **Step 1: 실패하는 테스트 작성** — `tmp_path`에 작은 zip(`model.bin`, `tokenizer.json` 가짜 내용)을 만들고 `file://` 주소로 받는다.

```python
def test_fetch_zip_verifies_and_extracts(tmp_path):
    url, digest = _make_zip(tmp_path)          # 헬퍼: zip 만들고 (file:// 주소, sha256) 반환
    d = fetch_zip(url, digest, tmp_path / "cache")
    assert (d / "model.bin").exists() and (d / "tokenizer.json").exists()

def test_fetch_zip_skips_when_present(tmp_path):
    url, digest = _make_zip(tmp_path)
    d1 = fetch_zip(url, digest, tmp_path / "cache")
    Path(url.removeprefix("file:///")).unlink()  # 원본을 지워도
    assert fetch_zip(url, digest, tmp_path / "cache") == d1   # 다시 받지 않는다

def test_hash_mismatch_deletes_and_raises(tmp_path):
    url, _ = _make_zip(tmp_path)
    with pytest.raises(ModelFileError, match="손상"):
        fetch_zip(url, "0" * 64, tmp_path / "cache")
    assert not any((tmp_path / "cache").rglob("*.zip"))

def test_partial_download_not_used(tmp_path):
    url, digest = _make_zip(tmp_path)
    cache = tmp_path / "cache"; cache.mkdir()
    (cache / (Path(url).name + ".part")).write_bytes(b"half")
    d = fetch_zip(url, digest, cache)
    assert (d / "model.bin").exists()

def test_cache_dir_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert model_cache_dir() == tmp_path / ".call-translator" / "models"

def test_local_folder_skips_hub(monkeypatch, tmp_path):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("hub 호출"))
    tr = LocalTranslator.__new__(LocalTranslator); tr._setup(str(tmp_path / "nllb-ft"))
    (tmp_path / "nllb-ft").mkdir()
    assert tr._resolve() == tmp_path / "nllb-ft" and tr._kind == "nllb"
```

- [ ] **Step 2: 실패 확인** — `.venv\Scripts\python -m pytest tests/test_translate.py -q` → ImportError(`fetch_zip`).
- [ ] **Step 3: 구현** — `_load`의 `snapshot_download` 줄을 `path = self._resolve()`로 바꾸고, `_resolve()`가 세 형식을 나눈다. `fetch_zip`: 대상 폴더 `cache_dir/<이름>`이 있으면 바로 반환, 아니면 `cache_dir/<파일>.part`로 받아(`urllib.request.urlopen`) SHA-256 계산 → 다르면 `.part` 삭제 후 `ModelFileError`, 같으면 `<이름>.tmp`에 풀고(`zipfile`, 경로 탈출 막기: 멤버 경로가 대상 밖이면 거부) rename, `.part` 삭제. `_kind`는 폴더/zip 이름에 `nllb`가 있으면 NLLB.
- [ ] **Step 4: 통과 확인** — 전체 `.venv\Scripts\python -m pytest -q` PASS(기존 `test_default_model_is_pinned`는 이 Task에서 아직 그대로 통과해야 함).

---

### Task 3: 평가 — 후보 추가 옵션, 채택 규칙

**Files:**
- Modify: `evaluation/translation_eval.py`
- Test: `tests/test_translation_eval.py`

**Interfaces:**
- Produces:
  - `adopt(old: dict, new: dict) -> tuple[bool, str]` — 행 형식은 기존(`chrf`, `median_s`, `added_mb`), 이유 문자열(한국어)과 함께.
  - CLI: `python -m evaluation.translation_eval --candidate NAME MODEL --only NAME [NAME …]` — `--candidate`는 반복 가능(라이선스 표시는 이름 앞부분 규칙 그대로), `--only`면 그 이름의 후보만 잰다(DeepL은 저장된 결과를 씀). 결과 파일은 `--only`가 있으면 `evaluation/translation_results_finetune.md/.json`에 쓰고 기존 결과를 덮지 않는다.
  - `--only`에 `NLLB-600M`과 새 후보가 모두 있으면 `adopt(기존, 새)` 결과를 결과 파일에 쓰고, 통과하면 `make_blind(sample, new_hyps, old_hyps)` → `evaluation/out/blind_ft.md` + 키.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
OLD = {"chrf": 30.9, "median_s": 0.10, "added_mb": 1000}

def test_adopt_needs_two_points():
    assert adopt(OLD, {**OLD, "chrf": 32.9})[0]
    assert not adopt(OLD, {**OLD, "chrf": 32.8})[0]

def test_adopt_rejects_slower_or_bigger():
    assert not adopt(OLD, {**OLD, "chrf": 40, "median_s": 0.13})[0]
    assert not adopt(OLD, {**OLD, "chrf": 40, "added_mb": 1201})[0]
    assert "메모리" in adopt(OLD, {**OLD, "chrf": 40, "added_mb": 1201})[1]

def test_cli_candidate_and_only():
    args = parse_args(["--candidate", "NLLB-600M-ft", "C:/m/ft", "--only", "NLLB-600M", "NLLB-600M-ft"])
    assert args.candidate == [["NLLB-600M-ft", "C:/m/ft"]] and args.only == ["NLLB-600M", "NLLB-600M-ft"]
```

- [ ] **Step 2: 실패 확인** — `.venv\Scripts\python -m pytest tests/test_translation_eval.py -q` → ImportError.
- [ ] **Step 3: 구현** — `parse_args(argv) -> argparse.Namespace`, `adopt`, `main(argv=None)`에서 후보 목록 = `CANDIDATES + args.candidate`, `--only` 거르기, 결과 파일 이름 분기.
- [ ] **Step 4: 통과 확인** — 전체 테스트 PASS.

---

### Task 4: 학습·변환 스크립트

**Files:**
- Create: `training/train.py`, `training/convert.py`, `requirements-train.txt`
- (테스트는 학습용 venv의 짧은 실행으로 대신 — 앱 `.venv`에는 torch가 없다)

**Interfaces:**
- Consumes: Task 1의 `train.jsonl`/`dev.jsonl`, `evaluation.metrics.chrf`.
- Produces:
  - `python training/train.py --data DIR --out DIR [--max_train N] [--max_steps N]` → `OUT/best/`(모델 + 토크나이저), `OUT/dev_scores.json`(단계별 dev chrF, 원본 모델의 dev chrF를 0단계로 포함).
  - `python training/convert.py --model OUT/best --out OUT/nllb-600m-ja-ko-ft-ct2` → CT2 int8 폴더 + 같은 10문장 비교 출력(`일치 n/10`).

- [ ] **Step 1: `requirements-train.txt`** — `torch`(설치 명령에 `--index-url https://download.pytorch.org/whl/cu124` 주석), `transformers>=4.44,<5`, `accelerate`, `sentencepiece`, `ctranslate2==4.9.1`. 실제 설치 버전은 `pip freeze`로 확인해 이 파일에 고정한다.
- [ ] **Step 2: `train.py` 구현** — 스펙의 값: `facebook/nllb-200-distilled-600M`, `NllbTokenizerFast.from_pretrained(..., src_lang="jpn_Jpan", tgt_lang="kor_Hang")`, `text_target=`로 라벨, 최대 길이 64, `model.model.shared.requires_grad_(False)`(출력층과 묶여 있음 — 얼린 뒤 학습 가능 파라미터 수를 출력), `Seq2SeqTrainingArguments(bf16=True, optim="adafactor", learning_rate=1e-4, warmup_steps=500, lr_scheduler_type="linear", num_train_epochs=1, per_device_train_batch_size=8, gradient_accumulation_steps=4, eval_strategy="steps", eval_steps=2000, save_steps=2000, save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="chrf", predict_with_generate=True, generation_max_length=64)`, 생성 설정 `forced_bos_token_id = tokenizer.convert_tokens_to_ids("kor_Hang")`, `compute_metrics`는 디코드 후 `chrf`. 학습 전에 원본 모델의 dev chrF를 재서 `dev_scores.json`에 0단계로. 끝나면 `trainer.save_model(OUT/best)` + `tokenizer.save_pretrained(OUT/best)`. 발산 판정(최종 dev chrF < 원본)이면 종료 코드 2.
- [ ] **Step 3: `convert.py` 구현** — `ctranslate2.converters.TransformersConverter(model, copy_files=["tokenizer.json"]).convert(out, quantization="int8")`, 그 뒤 dev 10문장을 transformers(빔 4, forced_bos)와 앱의 `LocalTranslator(out)`로 번역해 같은 수 출력.
- [ ] **Step 4: 짧은 실행 확인 (Task 5 Step 3에서)** — `--max_train 200 --max_steps 20`이 오류 없이 끝나고 `best/`와 `dev_scores.json`이 생김.

---

### Task 5: 실행 (사용자 참여)

- [ ] **Step 1: 허락 받기** — 다운로드(자막 약 32MB, 원본 모델 약 2.5GB, 학습 도구 약 3GB, 모두 `%USERPROFILE%/call-translator-train/` 아래)와 학습 시간(몇 시간, 그동안 게임 불가) 알리기. GPU 쓰는 프로그램(크롬, 디스코드, 월페이퍼 엔진, 오버레이)을 꺼 달라고 요청.
- [ ] **Step 2: 준비** — 학습용 venv 만들기(`py -3.12 -m venv %USERPROFILE%/call-translator-train/venv`), `requirements-train.txt` 설치, `.venv\Scripts\python -m training.prepare_data --out …/data`. 통계 확인.
- [ ] **Step 3: 짧은 실행** — Task 4 Step 4. `nvidia-smi`로 최대 메모리 확인. 메모리 부족이면 배치 4 × 누적 8 → 그래도 안 되면 멈추고 LoRA 전환을 기록하고 사용자에게 알림.
- [ ] **Step 4: 본 학습** — 백그라운드, `HF_HOME` 설정, 로그는 `…/out/train.log`. 예상 시간이 6시간을 넘으면 `--max_train`을 줄이고 기록.
- [ ] **Step 5: 변환·평가** — `convert.py`(일치 10/10이 아니면 멈추고 조사), `.venv\Scripts\python -m evaluation.translation_eval --candidate NLLB-600M-ft <ct2 폴더> --only NLLB-600M NLLB-600M-ft`. 개발용 chrF(원본 vs 학습)도 기록.
- [ ] **Step 6: 판정** — `adopt` 통과면 `blind_ft.md` 20문장을 사용자에게 보여주고 판정을 집계. 통과하지 못하면 Task 7로.

---

### Task 6: 배포 (채택될 때만)

- [ ] **Step 1** — CT2 폴더를 `nllb-600m-ja-ko-ft-v1.zip`으로 묶고 SHA-256 계산.
- [ ] **Step 2** — 사용자에게: `SeolHa1224/call-translator`에서 Release 만들기(태그 `model-nllb-600m-ja-ko-v1`), zip 올리기. 사용자가 올린 뒤 받은 주소로 `fetch_zip`이 동작하는지 실제로 받아서 확인.
- [ ] **Step 3** — `translate.LOCAL_MODEL = "https://github.com/SeolHa1224/call-translator/releases/download/model-nllb-600m-ja-ko-v1/nllb-600m-ja-ko-ft-v1.zip#sha256=<hex>"`. `test_default_model_is_pinned`를 "`@` 또는 `#sha256=`가 있음"으로 고친다(먼저 실패 확인 후).
- [ ] **Step 4** — 키 없는 경로 확인: `make_translator` → Whisper 순서로 올리고 번역 한 문장.

---

### Task 7: 문서

- [ ] **Step 1** — README `### 5. 대화체 데이터로 추가 학습`: 데이터·거르기 통계 요약, 학습 설정(얼린 임베딩 이유 포함), 결과 표(기존 vs 학습, Tatoeba chrF·개발용 chrF·시간·메모리), 채택 여부와 이유, 블라인드 결과(했으면), 재현 명령, 라이선스(학습 모델도 CC BY-NC, OpenSubtitles 출처).
- [ ] **Step 2** — `docs/decisions.md` `## 12. 왜 이렇게 추가 학습했나?`: 데이터 선택(A안), 누설 방지, 임베딩 얼리기, 재학습 조건, 채택 규칙, 결과. 태그 형식 유지.
- [ ] **Step 3** — 확인: `git status`에 데이터·체크포인트·zip이 없음, 전체 테스트 PASS.
