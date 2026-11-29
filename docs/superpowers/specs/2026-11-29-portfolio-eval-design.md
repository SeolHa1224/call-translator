# 포트폴리오화 + 재현 가능한 인식 평가 — 설계

## 의도

call-translator(일본어 통화 음성 → 한국어 자막, 듣기 전용)를 GitHub에 공개해 **한국 회사 AI 개발자 취업용 포트폴리오**로 만든다.
내세울 것은 "만들었다"가 아니라 **"실사용 문제를 데이터로 찾고, 측정해서 개선했다"**이다.
지금 근거 수치(강제 잘림 75→22개 등)는 공개할 수 없는 실사용 녹음(타인 목소리)에서 나왔으므로,
**누구나 다시 돌려볼 수 있는 공개 데이터 평가**를 추가해 개선을 증명한다.

## 목표

- 공개 데이터셋(ReazonSpeech tiny)으로 만든 긴 연속 음성에 **앱의 실제 코드**(자르기 → 인식 → 언어 필터)를 그대로 흘려 글자 오류율(CER)을 측정하는 평가 스크립트.
- 비교표: 자르기(옛 RMS vs 현재 VAD) × 모델(turbo vs large-v3) 2×2 + 출발점 1행.
- 포트폴리오용 한국어 README: 문제 → 구조 → 개선 과정(수치) → 재현 방법 → 한계.
- 면접 대비: 사용자가 각 결정의 이유를 직접 설명할 수 있게 하는 결정 기록 문서.
- 오래된 문서 정리, 라이선스, 로컬 git 저장소.

## 비목표

- 기능 추가(디스코드 봇, 사람별 음성 분리, 말하기 기능 부활).
- 잡음 섞은 평가(방법 3) — README "다음 과제"에 한 줄로만.
- 번역(DeepL) 품질 평가 — 인식만 잰다.
- 새 모델 다운로드(kotoba 등).

## 반(反)목표 — 이러면 기술적으로 돌아가도 실패

- DeepL 키(`config.json`)나 실사용 녹음·타인 목소리가 저장소에 들어감.
- ReazonSpeech 오디오·정답 문장이 저장소에 들어감(재배포 금지, 정보 분석 목적으로만 사용 가능).
- 평가가 앱과 **다른 코드**로 돌아서 "평가용으로만 좋은" 숫자가 나옴.
- 숫자를 좋게 보이려고 평가 조건을 고르거나 결과를 빼먹음. 나쁜 결과가 나와도 그대로 싣는다.
- 사용자가 설명하지 못하는 코드·주장.

## 제약

- Windows 11, RTX 4060 Ti 8GB, Python 3.12 venv(`.venv`, pip은 `.venv\Scripts\python -m pip`로).
- 유료 LLM 토큰 사용 없음.
- ReazonSpeech는 게이트 데이터셋: 사용자가 직접 Hugging Face 가입·약관 동의·`hf auth login`. Claude는 계정 가입·토큰 입력을 대신 하지 않는다. 다운로드(약 600MB)는 사용자 허락 후.
- 공식 로딩 방식은 원격 파이썬 스크립트(`reazonspeech.py`, trust_remote_code). 이를 실행하지 않고, 동의 후 스크립트를 **읽어서** tiny 파일 위치만 알아낸 뒤 `huggingface_hub`로 파일을 직접 받는다.
- git 커밋·GitHub 저장소 생성·푸시는 사용자가 명시적으로 요청할 때만.

## 검토한 방법

| 방법 | 내용 | 결과 |
|---|---|---|
| 1. 문장 단위 비교 | 잘린 문장을 모델에 하나씩 넣어 CER | 자르기 개선을 못 잼. 흔한 벤치마크 |
| **2. 긴 스트림 평가 (선택)** | 문장을 틈을 두고 이어 붙인 긴 오디오를 실제 파이프라인에 흘림 | 실시간 파이프라인 전체 개선을 재현 가능하게 증명 |
| 3. 2 + 잡음 | 게임 소음 섞기 | 잡음 데이터셋(수 GB) 필요, 범위 과다 |

데이터셋: **ReazonSpeech tiny**(TV 방송, 자연스러운 말투, 약 600MB/8.5시간, FLAC 16kHz, 정답 필드 `transcription`)를 사용자가 선택. FLEURS(낭독체, 로그인 불필요)는 실제 대화와 거리가 있어 제외.

## 사용자가 정한 것

- 방법 2 + ReazonSpeech tiny.
- 비교 축: 자르기 RMS vs VAD × 모델 turbo vs large-v3.
- README는 한국어 중심, "측정해서 개선했다"를 앞에.

## 평가 설계 (Claude의 결정 — 근거 포함, 바꿀 수 있음)

**표본.** tiny에서 고정 시드로 300문장을 뽑는다. 연속성을 살리려고 **데이터셋 순서상 이어진 문장 30개짜리 묶음 10개**를 고른다(같은 방송 흐름일 가능성이 높아 실제 대화에 가깝다). 고른 문장의 `name` 목록만 `eval/manifest.txt`로 커밋한다(오디오·정답은 커밋 안 함).

**스트림 만들기.** 묶음마다 문장 오디오를 이어 붙이고 사이에 무음 틈을 넣는다. 틈 길이는 고정 시드로 뽑는다: 30%는 0.1–0.4초(VAD 침묵 기준 0.5초보다 짧은 빠른 주고받기), 50%는 0.4–1.0초, 20%는 1.0–2.0초. 정답 = 그 묶음 문장들의 `transcription`을 순서대로 이은 것.

**흘려 넣기.** 스트림을 0.1초 청크로 쪼개 자르기 함수에 넣는다(앱의 `loopback_chunks`와 같은 크기). 자르기는 청크 순서만 보는 결정적 함수라, 실시간보다 빨리 넣어도 자르는 결과는 실제와 같다. 잘린 조각마다 앱과 **같은 판정**으로 인식한다: `language=None`으로 감지, `is_noise`이거나 일본어가 아니면 버림. 버려진 조각은 그대로 누락 오류로 잡힌다(정직한 측정).

  - 같은 판정을 쓰려고 `pipeline.py`에서 인식+필터 부분을 함수로 떼어낸다(예: `recognize(audio, recognizer, listen_lang) -> Transcript | None`). `handle_incoming`과 평가가 둘 다 이것을 부른다.

**비교 조건 (5행).**

| 행 | 자르기 | 모델 | beam |
|---|---|---|---|
| 출발점(처음 실사용 설정) | RMS (rms 0.01, 침묵 0.6초, 최대 4.0초) | large-v3-turbo | 1 |
| A | RMS (같은 설정) | large-v3-turbo | 5 |
| B | RMS | large-v3 | 5 |
| C | VAD (현재 `split_speech` 기본값) | large-v3-turbo | 5 |
| D = 현재 앱 | VAD | large-v3 | 5 |

  - 옛 RMS 자르기(`split_utterances`)는 앱에서 지웠으므로 `eval/baseline_rms.py`에 **기준선으로만** 되살린다. 원본 코드는 부록 A.
  - Recognizer에 beam을 바꿀 수 있는 인자를 더하되 기본값은 지금과 같은 5.

**지표.** 행마다:
- **CER**(주 지표) = 전체 편집거리 합 / 전체 정답 글자 수. 스트림 단위로 정답 전체와 인식 결과 전체(조각을 순서대로 이음)를 비교. 정규화: NFKC → 문장부호(유니코드 P*)·공백(Z*) 제거.
- 조각 수, 강제로 잘린 조각 수(최대 길이에 닿은 것), 버려진 조각 수(잡음·비일본어).
- 처리 속도 RTF = 처리 시간 / 오디오 길이(RTX 4060 Ti 기준).

**알려진 한계 (README에도 명시).** 표기 차이(分かる/わかる, 漢数字/숫자)도 오류로 센다. TV 방송은 게임 보이스챗과 다르다. 틈은 디지털 무음이라 실제 배경 소음보다 쉽다.

**출력.** `eval/results.md`(표)와 `eval/results.json`. 조각별 인식 결과는 `eval/out/`(gitignore). 데이터는 `eval/data/`(gitignore).

**편집거리는 직접 구현**(짧은 동적계획법 함수 + 테스트). 의존성을 늘리지 않는다.

## 포트폴리오 정리 (Claude의 결정)

- **README 구조**: 한 줄 소개와 데모 GIF → 문제와 결과 요약 → 구조도(mermaid: 루프백 → prefetch → VAD 자르기 → Whisper → 언어 필터 → DeepL(맥락 3문장) → 자막 창) → 개선 과정(실사용 녹음 분석 수치는 "비공개 녹음"이라고 밝히고, 공개 평가표 함께) → 평가 재현 방법 → 설치·사용(현재 내용) → 한계와 다음 과제.
- **데모 GIF**: 사용자가 직접 녹화한다. 타인 목소리가 담긴 녹음이나 저작권 있는 영상은 쓰지 않는다(본인 음성, 또는 재사용이 허용된 영상).
- **결정 기록** `docs/decisions.md`: "왜 X인가?" 질문-답 형식으로. 각 답에 근거 수치를 단다. 예: 왜 VAD인가, 왜 large-v3인가(turbo 대비 속도·VRAM·정확도), 왜 언어 확률 컷을 안 두나, 왜 DeepL 맥락은 3문장인가, 왜 initial_prompt는 안 쓰나(반복 누출로 악화), 왜 prefetch 스레드가 필요한가.
- **오래된 문서**: `docs/superpowers/specs/2026-11-29-call-translator-design.md`, `docs/superpowers/plans/2026-11-29-call-translator.md`는 말하기 기능·turbo·RMS를 설명하는 낡은 문서라 삭제. 이 설계 문서는 남긴다.
- **라이선스**: MIT.
- **requirements.txt**: `huggingface_hub` 명시(평가에서 직접 import).
- **.gitignore**: `eval/data/`, `eval/out/` 추가.
- **git**: `call-translator/`에서 `git init`까지 준비. 첫 커밋 전에 키(`:fx`)·녹음 파일이 없는지 검사. 커밋·GitHub 업로드는 사용자 요청 시.
- **면접 대비 마무리**: 다 만든 뒤 대화로 코드와 결정을 같이 훑는 시간을 갖는다.

## 부록 A — 옛 RMS 자르기 원본 코드 (개발 대화 기록에서 복구)

`eval/baseline_rms.py`에 이 코드를 그대로 옮긴다. 실사용 때는 `max_utterance_s=4.0`이었다(기본값은 10.0이었다가 4.0으로 바뀜). `MIN_UTTERANCE_S`는 현재 `audio.py`의 0.3과 같다.

```python
def split_utterances(chunks: Iterable[np.ndarray], sample_rate: int = 16000, silence_rms: float = 0.01,
                     min_silence_s: float = 0.6, max_utterance_s: float = 4.0) -> Iterator[np.ndarray]:
    buf: list[np.ndarray] = []
    size = 0
    silent = 0  # 말하는 중 끝에 쌓인 무음 샘플 수

    def flush():
        nonlocal buf, size, silent
        audio = np.concatenate(buf)[:size - silent] if buf else np.zeros(0, np.float32)
        buf, size, silent = [], 0, 0
        return audio if len(audio) >= MIN_UTTERANCE_S * sample_rate else None

    for chunk in chunks:
        loud = len(chunk) and float(np.sqrt(np.mean(chunk ** 2))) >= silence_rms
        if loud:
            silent = 0
        elif not buf:
            continue
        else:
            silent += len(chunk)
        buf.append(chunk)
        size += len(chunk)
        if silent >= min_silence_s * sample_rate or size >= max_utterance_s * sample_rate:
            out = flush()
            if out is not None:
                yield out
    if buf:
        out = flush()
        if out is not None:
            yield out
```

(청크별 RMS, 버퍼는 첫 큰 소리 청크부터 시작, 끝의 무음만 잘라냄, 강제 잘림 뒤엔 빈 버퍼로 새로 시작.)

## 부록 B — 비공개 실사용 측정 수치 (README·decisions.md 인용용)

녹음 원본은 타인 목소리라 공개하지 않는다. README에는 "비공개 녹음에서 측정"이라고 밝힌다.

- **처음 설정**(turbo, beam 1, RMS 자르기, 최대 4초)으로 게임 세션: 조각 108개 중 75개가 4.0초 강제 잘림, 일본어로 표시된 줄은 6개.
- **같은 게임 녹음에 VAD 자르기**: 조각 63개, 강제 잘림 22개(8초 기준), 1초 미만 7개, 중간값 4.3초.
- **일본어 대화 영상(878초)**: RMS 213조각(일본어 40, 강제 27) vs VAD 230조각(일본어 47). 개선된 VAD(현재 코드): 217조각, 강제 6(≥7.9초), 1초 미만 76, 중간값 1.4초. Silero는 8초 버퍼당 65ms.
- **모델 비교**(일본어 47조각, beam 5): turbo 0.209초/조각 / kotoba-v2.0 0.189초(+약 0.9GB VRAM, turbo보다 낫지 않음) / large-v3 0.639초(+약 1.9GB, turbo보다 약 8개 나음, 약 2개 나쁨). 주의: 85초 지점 "どんな曲が一番好きですか?"는 실제로 한국어 발화였으므로 정답 사례로 쓰지 말 것.
- **정성 관찰(수치 없음 — 그렇게 표시)**: Whisper `initial_prompt`에 앞 문맥을 넣으면 반복이 새어 나와 오히려 나빠짐(기각). "중국어로 감지된 조각이 사실 일본어"라는 가설은 틀림(기각). DeepL 맥락 적용 후 말투가 일관되게 반말로 맞춰짐(예: 本当に? 정말요?→정말?), 퇴보 1건(曲がっちゃうから → "곡이 틀어질").
- **판단(측정 아님 — 그렇게 표시)**: 언어 확률 컷을 두지 않는 이유는 짧은 일본어 콜의 감지 확률이 낮게 나와서(코드 주석). DeepL 맥락 3문장은 경험적 선택.
- 공개 평가가 이 수치와 다르게 나오면 둘 다 싣고 차이를 설명한다.

## 빌더에게 맡기는 것

- tiny 파일의 정확한 위치·형식(동의 후 `reazonspeech.py`를 읽고 확인). 압축 해제는 별도 폴더에, tar는 `filter="data"`로.
- 평가 스크립트의 파일 나누기와 CLI 모양.
- 표본이 300문장 미만이 되거나 묶음 조건을 못 맞추면 합리적으로 조정하고 결과에 적기.
- README 문장과 구조도 세부.
