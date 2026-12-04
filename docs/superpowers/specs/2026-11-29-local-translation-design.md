# 키 없이 쓰는 로컬 번역 — 설계

## 의도

GitHub에서 받은 사람이 DeepL 키를 발급받지 않고도 `pip install` → 실행만으로 바로 쓰게 한다.
사용자(seolha1224)의 요구: "최대한 사양을 안 쓰면서 원래(DeepL)와 같은 성능". 포트폴리오(한국 회사 AI 개발자 취업용)이므로
모델 선택은 짐작이 아니라 측정으로 하고, 결과가 기대에 못 미쳐도 숫자 그대로 싣는다.

## 목표

- 키가 비어 있으면 PC(GPU)에서 도는 번역 모델로 일본어→한국어를 번역한다. 모델은 첫 실행 때 자동으로 받는다(Whisper와 같은 방식).
- 키가 있으면 지금처럼 DeepL을 쓴다(동작 변화 없음).
- 로컬 모델은 "DeepL만큼 번역하는 것 중 가장 작은 것"을 공개 데이터 평가로 고른다.
- 평가는 `evaluation/`의 인식 평가처럼 누구나 다시 돌릴 수 있게 만든다.

## 비목표

- Whisper 모델 변경(사용자가 large-v3 유지로 결정함). turbo 전환은 이번 범위 밖.
- GPU 없는 PC 지원(앱이 이미 NVIDIA GPU를 전제함).
- DeepL 실패(한도 초과 등) 시 로컬로 자동 전환 — 요청되지 않음.
- 번역 모델 선택용 설정 항목 추가 — 고른 모델 하나를 코드 상수로 둔다.

## 반(反)목표

- 받은 사람이 토큰·로그인·약관 동의를 해야 하는 모델(게이트 모델)을 기본값으로 쓰는 것.
- 비공식 웹 번역 주소(구글 번역 등)를 쓰는 것 — 약관 위반·언제든 막힘.
- 새 무거운 의존성(torch, transformers)을 앱 실행에 요구하는 것.
- 사용자의 현재 품질(DeepL)이 떨어지는 것.
- 평가 데이터 원문을 저장소에 올리는 것(문장 ID만 올린다 — ReazonSpeech 평가와 같은 원칙).

## 제약

- GPU: RTX 4060 Ti 8GB. 번역 모델은 Whisper large-v3(int8_float16)와 **동시에** 올라가야 한다.
- 이미 설치된 것만으로 돌아야 한다: `ctranslate2`(4.9.1), `tokenizers`, `huggingface_hub`(faster-whisper가 함께 설치).
  필요하면 `sentencepiece` 정도의 작은 의존성만 허용.
- 통화 자막이므로 문장당 번역 시간이 짧아야 한다(목표 0.5초 이내, 인식 시간과 합쳐 체감 지연이 늘지 않게).
- 다운로드는 사용자 허락을 받고 한다(데이터·후보 모델 각각 크기를 알리고).
- DeepL 기준선 측정은 사용자 키를 쓴다(약 1만 자, 무료 한도 100만 자). 키는 `config.json`(gitignore)에서만 읽는다.
- 커밋·푸시는 사용자가 요청할 때만.

## 검토한 방법

| 방법 | 장점 | 단점 | 결과 |
|---|---|---|---|
| 1. 키 없으면 로컬, 키 있으면 DeepL | 받은 사람은 키 없이, 사용자는 현재 품질 유지 | 키 없는 사람의 품질은 DeepL보다 낮을 수 있음 | **선택** |
| 2. DeepL 제거, 로컬만 | 설정 단순 | 사용자 품질도 떨어질 수 있음 | 기각 |
| 3. 키 없는 비공식 웹 번역 | 받을 것 없음, 품질 좋음 | 약관 문제, 불안정, 포트폴리오 감점 | 기각 |

## 사용자가 정한 것

- 방법 1.
- 기준: 가장 적은 사양으로 DeepL과 같은 성능.
- 설계 전체 승인(2026-11-29).

## 번역 평가 설계 (Claude의 결정 — 근거 포함)

**데이터.** Tatoeba 일본어–한국어 문장 쌍(CC BY 2.0 FR). 짧은 구어체 문장이 많아 통화와 가깝다.
- 시드 0으로 300쌍을 뽑아 문장 ID 목록(`evaluation/translation_manifest.txt`)만 커밋한다. 원문은 `evaluation/data/`(gitignore)에 둔다.
- 한 일본어 문장에 한국어 번역이 여럿이면 첫 번째(ID가 가장 작은 것) 하나만 정답으로 쓴다.
- 너무 짧은 문장(일본어 3자 미만)은 뺀다 — 점수가 한 글자에 크게 흔들린다.

**후보 (작은 순).** 모두 CTranslate2로 돌리고, 미리 변환된 공개 저장소가 있어야 한다(받은 사람이 변환할 수 없으므로).
게이트(토큰·약관 동의가 필요한) 저장소는 쓰지 않는다.
1. Qwen3-0.6B (Apache 2.0) — `jncraton/Qwen3-0.6B-ct2-int8`, 약 0.6GB
2. NLLB-200-distilled-600M (CC BY-NC 4.0) — `JustFrederik/nllb-200-distilled-600M-ct2-int8`, 약 0.6GB
3. Qwen3-1.7B (Apache 2.0) — `jncraton/Qwen3-1.7B-ct2-int8`, 약 1.7GB
4. NLLB-200-distilled-1.3B (CC BY-NC 4.0) — `JustFrederik/nllb-200-1.3B-ct2-int8`, 약 1.4GB
5. Qwen3-4B-Instruct-2507 (Apache 2.0) — `jncraton/Qwen3-4B-Instruct-2507-ct2-int8`, 약 4.0GB

(2026-11-29 확인: 모두 게이트 없음, `tokenizer.json` 포함. CTranslate2 4.9.1은 Qwen3·M2M100(NLLB) 변환을 지원한다.
Qwen2.5 int8 변환본으로 알려진 ctranslate2-4you 저장소는 접근 불가(401)라 Qwen3로 갔다.)
Qwen3 0.6B/1.7B는 생각 모드가 있는 모델이라 빈 think 블록을 넣어 끈다. 4B-Instruct-2507은 생각 모드가 없다.
7B 이상은 Whisper와 함께 8GB에 안 들어간다.

[Claude의 결정] 비상업 라이선스(NLLB, Qwen2.5-3B)도 후보로 둔다. 앱은 모델을 포함하지 않고 실행 때 받으며 판매하지 않는다.
결과가 비슷하면(chrF 1점 이내) 자유 라이선스 모델을 고르고, 비상업 모델을 고르면 README에 라이선스를 적는다.
기준선: DeepL(현재 앱과 같은 호출, 맥락 없음).

**지표.**
- chrF(글자 6-gram, β=2, 공백 제외 — sacrebleu chrF 기본값과 같은 정의). 한국어 띄어쓰기 차이에 덜 흔들리고 BLEU보다 짧은 문장에 안정적이다.
- 문장당 번역 시간(중앙값), 모델을 올린 뒤 늘어난 GPU 메모리(`nvidia-smi` memory.used 차이).
- 메모리·시간은 Whisper large-v3를 함께 올린 상태에서 잰다(실제 앱 상황).

**사람 판정.** 점수만으로는 말투·자연스러움을 못 본다. 최종 후보와 DeepL의 번역 20문장을 무작위 순서로 이름을 가려 보여주고 사용자가 고른다.
결과(어느 쪽을 몇 번 골랐는지)는 숫자로 기록한다.

**고르는 규칙.** 두 가지는 반드시 지킨다: Whisper large-v3와 함께 8GB에 올라가고(여유 0.5GB 이상), 문장당 0.5초 이내(중앙값).
이 둘을 지키는 후보 중 작은 것부터 보고, DeepL과 chrF 차이가 3점 이내인 첫 후보를 고른다.
없으면 두 조건을 지키는 후보 중 chrF가 가장 높은 것을 고르고 DeepL과의 차이를 README에 그대로 적는다. [Claude의 결정]
사람 판정에서 DeepL이 압도적(20 중 16 이상)이면 결과를 사용자에게 보여주고 다음 후보로 갈지 함께 정한다.

**출력.** `evaluation/translation_results.md` / `.json` (후보별 chrF, 시간, 메모리, 날짜, GPU, 한계).
한계에 적을 것: Tatoeba는 문장이 독립이라 맥락 3문장 효과는 재지 않는다. 정답 번역이 하나뿐이라 맞는 다른 표현도 감점된다.

## 앱 변경 (Claude의 결정)

- `translate.py`에 `LocalTranslator`를 추가한다. `Translator`와 같은 `translate(text, source, target, context="")`를 갖는다.
  - Qwen이면 ChatML 형식 프롬프트(시스템: 번역만 출력, 사용자: 맥락 + 번역할 문장), 탐욕 디코딩, 최대 길이 제한. `tokenizers`로 `tokenizer.json`을 직접 읽는다.
  - NLLB면 `ctranslate2.Translator`, 언어 코드 `jpn_Jpan` → `kor_Hang`, 맥락은 쓰지 않는다.
  - 고른 모델의 저장소 이름은 `translate.py` 상수 하나.
  - 첫 실행 때 `huggingface_hub.snapshot_download`로 받는다(게이트 없는 공개 저장소이므로 토큰 불필요).
- `app.py`
  - `load_config`는 키가 비어도 종료하지 않는다.
  - `boot`: 키가 있으면 `Translator`, 없으면 `LocalTranslator`. 자막 창에 어느 번역기를 쓰는지 한 줄 알린다("번역: DeepL" / "번역: 로컬(모델 이름)").
  - 모델 받는 동안 "번역 모델 받는 중(처음 한 번)..." 표시.
- [Claude의 결정] `LocalTranslator`는 일본어→한국어만 지원한다. 키가 없는데 `listen_lang`/`my_lang`이 ja/ko가 아니면
  시작할 때 "이 언어 조합은 DeepL 키가 필요합니다"를 자막 창에 띄운다(평가하지 않은 조합을 조용히 돌리지 않는다).
- 테스트: 키 없을 때 `load_config`가 종료하지 않음, `LocalTranslator`가 가짜 생성기로 프롬프트를 올바르게 만들고 출력을 다듬음.
- 문서: README(설치에서 DeepL 키를 "선택"으로, 평가 표 추가, 모델 라이선스 안내), `docs/decisions.md`에 "왜 이 로컬 번역 모델인가" 항목.

## 빌더에게 맡기는 것

- Tatoeba 데이터를 받는 정확한 주소(언어별 내보내기 파일 vs 전체 내보내기)와 파싱.
- 각 후보의 미리 변환된 CTranslate2 저장소 선택(int8 우선). 없으면 그 후보를 빼고 이유를 결과에 적는다.
- Qwen 프롬프트 문구와 최대 생성 길이, 출력 다듬기(따옴표·설명 붙는 경우 제거).
- chrF 구현(직접 작성 + 테스트, 또는 sacrebleu를 평가용으로만 설치 — 앱 의존성에는 넣지 않음).
