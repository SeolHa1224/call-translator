# NLLB-600M 대화체 파인튜닝 — 설계

## 의도

키 없는 사용자가 쓰는 로컬 번역(NLLB-200-distilled-600M)과 DeepL의 차이(Tatoeba chrF 30.9 vs 47.1, 블라인드 DeepL 10 : NLLB 3 : 비슷함 6)를 줄인다.
사용자(seolha1224)의 조건: 게임과 같이 돌리므로 **GPU 메모리를 더 쓰지 않는다**, 받는 사람은 **키·토큰 없이** 쓴다.
포트폴리오(한국 회사 AI 개발자 취업용)의 핵심 이야기 — "데이터 수집·정제 → 학습 → 공정한 평가로 개선 폭 입증" — 가 된다. 결과가 기대보다 작아도 숫자 그대로 싣는다.

## 목표

- OpenSubtitles 일본어–한국어 자막 쌍으로 NLLB-600M을 추가 학습한다.
- 학습한 모델을 CTranslate2 int8로 바꿔 지금과 같은 방식(`LocalTranslator`)으로 쓴다. 크기·메모리·속도는 지금과 같아야 한다.
- 기존 Tatoeba 300문장 평가로 전후를 비교한다(평가 문장은 학습에 절대 넣지 않는다).
- 채택되면 받는 사람이 토큰 없이 받을 수 있는 곳(GitHub Release)에 올리고, 앱이 그 파일을 받아 쓴다.

## 비목표

- 더 큰 모델, 다른 모델 계열(사용자 조건: GPU 메모리 증가 금지).
- 하이퍼파라미터 탐색 — 한 번의 학습으로 끝낸다. [Claude의 결정] 두 번째 학습은 **충돌·메모리 부족·발산(개발용 chrF가 원본보다 낮아짐)일 때만**, 개발용 쌍만 보고 한다. Tatoeba 점수는 최종 모델에 한 번만 잰다 — Tatoeba를 보고 다시 학습하면 시험 문제를 보고 공부하는 셈이라 평가가 공정하지 않다.
- AI Hub 등 가입이 필요한 데이터(사용자가 A안 선택).
- DeepL 출력을 학습 데이터로 쓰는 것(DeepL 약관 위험).

## 반(反)목표

- 평가 문장(Tatoeba)이 학습에 섞이는 것 — 점수가 부풀어 의미가 없어진다.
- 앱 실행 환경(`requirements.txt`)에 torch·transformers가 들어가는 것.
- 받는 사람에게 토큰·로그인을 요구하는 배포.
- 나빠졌는데 채택하는 것. 일부 지표만 골라 좋다고 쓰는 것.

## 제약

- GPU: RTX 4060 Ti 8GB(bf16 지원). 학습 중에는 게임·번역기 앱을 끈다. PC가 몇 시간 켜져 있어야 한다.
- 학습 도구는 별도 가상환경에만 설치한다. 앱 `.venv`는 건드리지 않는다. [Claude의 결정] 학습용 가상환경·모델 캐시·체크포인트는 **OneDrive 밖** `%USERPROFILE%/call-translator-train/`(`venv`, `hf_home`=HF_HOME, `out`)에 둔다 — 수 GB가 동기화되고, 동기화 중 파일 잠금으로 체크포인트 저장이 실패할 수 있다.
- 학습 전 사용자에게 GPU를 쓰는 프로그램(크롬, 디스코드, 월페이퍼 엔진, 오버레이 등)을 꺼 달라고 한다. 측정 때 이들이 약 2.5GB를 쓰고 있었다. 시작 전 `nvidia-smi`로 남은 메모리를 확인한다.
- 학습용 가상환경의 `ctranslate2`는 앱과 같은 4.9.1로, `transformers`는 변환기가 지원하는 4.x로 고정한다.
- 다운로드(사용자 허락 후): OpenSubtitles v2024 ja-ko 약 32MB, 원본 모델 `facebook/nllb-200-distilled-600M` 약 2.5GB(게이트 없음), torch(CUDA)·transformers 등 약 3GB.
- 라이선스: NLLB CC BY-NC 4.0 → 학습한 모델도 비상업. OpenSubtitles는 OPUS 인용 조건(Lison & Tiedemann 2016), 자막 원저작권은 불명확 — README에 출처와 함께 밝힌다. 데이터 원문은 커밋하지 않는다.
- 커밋·푸시·Release 업로드는 사용자가 요청할 때만. Release 업로드는 사용자가 브라우저에서 직접 한다(토큰 불필요).

## 검토한 방법

| 방법 | 장점 | 단점 | 결과 |
|---|---|---|---|
| 1. 전체 파인튜닝(bf16 + Adafactor) | 가장 큰 개선 여지, 변환이 단순(그대로 CT2 변환) | 8GB에 빠듯 — 배치 작게, 그래디언트 누적 | **선택 [Claude의 결정]** |
| 2. LoRA | 메모리 여유, 빠름 | 의존성(peft) 추가, 병합 후 변환 필요, 보통 개선 폭이 작음 | 1이 메모리에 안 들어가면 대안 |
| 3. 큰 모델로 번역문을 만들어 증류 | 데이터 정답 품질이 좋아질 수 있음 | 교사(Qwen3-4B)도 DeepL보다 약함, 생성에 오래 걸림 | 기각 |

## 사용자가 정한 것

- 파인튜닝 진행, 데이터는 OpenSubtitles(A안) (2026-11-30).
- GPU 메모리 증가 금지(2026-11-30).

## 데이터 (Claude의 결정)

- OpenSubtitles v2024 moses `ja-ko.txt.zip`(https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/moses/ja-ko.txt.zip). 줄 단위로 맞춰진 두 파일.
- 거르기(순서대로):
  1. 앞뒤 공백·자막 기호(`-`, `♪`, `（…）` 효과음 설명 등) 정리, 빈 줄 제거.
  2. 일본어 쪽에 가나나 한자가 없거나, 한국어 쪽에 한글이 없으면 제거.
  3. 길이: 일본어 2~80자, 한국어 1~100자, 글자 수 비율(ko/ja) 0.3~3.0 밖이면 제거(줄 맞춤 틀린 쌍).
  4. 같은 일본어 문장이 여러 번이면 한 쌍만(첫 번째).
  5. **누설 방지**: NFKC 정규화 후 공백·문장부호를 뺀 일본어가 Tatoeba 전체 일본어 문장 중 하나와 같으면 제거(평가 300문장뿐 아니라 Tatoeba 전체).
- 남은 것에서 시드 0으로 개발용 2,000쌍을 떼고, 학습은 최대 300,000쌍(더 적으면 전부).
- 거르기 통계(단계별 남은 수)를 `evaluation/finetune_data_stats.md`로 커밋한다(원문은 커밋하지 않음).

## 학습 (Claude의 결정, 숫자는 시작값)

- `transformers` `Seq2SeqTrainer`, 원본 `facebook/nllb-200-distilled-600M`, src `jpn_Jpan` → tgt `kor_Hang`.
- bf16 **혼합 정밀도**(가중치는 fp32 유지 — 순수 bf16 가중치는 1e-4 학습률에서 업데이트가 반올림으로 사라진다), Adafactor, 학습률 1e-4(워밍업 500단계, 선형 감소), 1 epoch, 배치 8 × 누적 4, 최대 길이 64 토큰.
- [Claude의 결정] **공유 임베딩(입력 임베딩 = 출력층, 615M 중 262M)은 얼린다.** 메모리를 가장 많이 먹는 건 가중치·기울기라서, 기울기를 안 만들면 약 1GB가 준다. 8GB에서 전체 학습이 들어가게 하는 가장 효과 큰 방법이다.
- 2,000단계마다 개발용 쌍에서 chrF를 재고(생성 설정에 `forced_bos_token_id = kor_Hang` — 없으면 엉뚱한 언어로 생성) 가장 좋은 체크포인트를 남긴다. 체크포인트 폴더에 토크나이저도 저장한다(변환기가 읽는다).
- 메모리 부족이면 배치 4 × 누적 8 → 그래도 안 되면 LoRA(방법 2)로. 바꾼 경우 결정 기록에 남긴다.
- 토크나이저는 기본 `NllbTokenizerFast`(`src_lang`/`tgt_lang`, `text_target=`)를 쓴다. `legacy_behaviour=True`는 쓰지 않는다(앱의 `[jpn_Jpan, …, </s>]` 입력과 맞아야 함).

## 변환·평가·채택 (Claude의 결정)

- `ct2-transformers-converter --quantization int8 --copy_files tokenizer.json`으로 변환(지금 쓰는 JustFrederik 변환본과 같은 형식).
- 변환 직후 몇 문장으로 학습 모델(transformers)과 변환 모델(CTranslate2, 앱의 `LocalTranslator`)의 번역이 같은지 확인한다.
- `evaluation/translation_eval.py`에 후보 `NLLB-600M-ft`(로컬 폴더)를 추가해 같은 300문장·같은 조건(Whisper 함께 올림)으로 잰다.
- **채택 규칙(학습 전에 고정)**: 같은 평가 실행에서 잰 기존 NLLB-600M보다 Tatoeba chrF가 **2점 이상** 높고, 문장당 시간·추가 메모리가 **같은 실행의** 기존 값의 1.2배 이내(실행마다 메모리·시간이 크게 흔들려서 — 868MB vs 1305MB — 따로 잰 값끼리는 비교하지 않는다). 채택 후보는 기존 NLLB와 새 모델의 블라인드 20문장을 사용자가 판정한다(새 모델이 지는 수가 이기는 수보다 많으면 채택하지 않는다).
- 이 규칙은 기존 `choose()`(DeepL과 비교하는 규칙)와 별개 함수로 만든다. 블라인드도 DeepL이 아니라 기존 NLLB와 비교한다.
- 개발용 OpenSubtitles 2,000쌍의 chrF(원본 vs 학습 모델)도 같이 싣는다. 채택은 Tatoeba로만 정한다.
- **예상되는 결과**: Tatoeba 정답은 존댓말·문어체가 많고 학습 데이터는 자막(구어체)이라, 보이스챗에는 더 자연스러워져도 Tatoeba 점수는 안 오르거나 떨어질 수 있다. 그러면 규칙대로 채택하지 않는다. 그것도 결과로 싣는다.
- 채택하지 않아도 결과(점수, 판정, 이유)를 README·decisions.md에 싣는다.

## 배포 (채택될 때만, Claude의 결정)

- 변환한 모델 폴더를 zip 하나로 묶어 사용자 GitHub 저장소의 Release(예: 태그 `model-nllb-600m-ja-ko-v1`)에 사용자가 직접 올린다.
- `LocalTranslator`가 `https://…zip` 형태의 모델 주소를 받으면: 사용자 캐시 폴더(`%LOCALAPPDATA%\call-translator\models\<이름>`)에 받고, **SHA-256을 확인**한 뒤 풀어서 쓴다. 이미 있으면 받지 않는다. 확인이 틀리면 지우고 오류("모델 파일이 손상됨")를 낸다.
- `translate.LOCAL_MODEL`을 그 주소와 해시로 바꾼다. 기존 HF 저장소 방식(`저장소@커밋`)과 로컬 폴더 경로(평가에서 학습 모델을 올리기 전에 잴 때)도 지원한다. 기존 테스트(`"@" in LOCAL_MODEL`)는 새 형식에 맞게 고친다.
- 올릴 곳: 사용자의 공개 저장소 `SeolHa1224/call-translator`의 Release.
- README: 학습 데이터 출처·라이선스(비상업), 재현 방법(학습 스크립트).

## 산출물

- `training/prepare_data.py`(받기·거르기·나누기), `training/train.py`, `training/convert.py`(또는 README의 명령), `requirements-train.txt`.
- 테스트: 거르기 규칙·누설 방지·zip 받기와 해시 확인(네트워크 없이).
- 결과: `evaluation/translation_results.md` 갱신(후보 추가), README 5절, decisions.md 12번.

## 빌더에게 맡기는 것

- 자막 기호 정리의 정확한 정규식, 학습 루프 세부(로그 주기 등), 체크포인트 저장 위치(`training/out/`, gitignore).
- 학습 데이터 수(300,000)는 첫 학습 시간이 6시간을 넘을 것 같으면 줄여도 된다(기록 필수).
