| 후보 | 저장소 | 라이선스 | chrF | DeepL과 차이 | 문장당 시간(중앙값) | 늘어난 GPU 메모리 | 남은 GPU 메모리 |
|---|---|---|---|---|---|---|---|
| DeepL (기준) | API | — | 47.1 | — | (50문장 묶음, 참고 안 함) | — | — |
| Qwen3-0.6B | `jncraton/Qwen3-0.6B-ct2-int8` | Apache 2.0 | 14.4 | -32.7 | 0.19초 | 258 MB | 3237 MB |
| NLLB-600M | `JustFrederik/nllb-200-distilled-600M-ct2-int8` | CC BY-NC 4.0 (비상업) | 30.9 | -16.2 | 0.10초 | 1305 MB | 2316 MB |
| Qwen3-1.7B | `jncraton/Qwen3-1.7B-ct2-int8` | Apache 2.0 | 25.9 | -21.3 | 0.24초 | 1742 MB | 1406 MB |
| NLLB-1.3B | `JustFrederik/nllb-200-1.3B-ct2-int8` | CC BY-NC 4.0 (비상업) | 30.8 | -16.3 | 0.19초 | 1774 MB | 1648 MB |
| Qwen3-4B | `jncraton/Qwen3-4B-Instruct-2507-ct2-int8` | Apache 2.0 | 29.5 | -17.6 | 0.46초 | 3199 MB | 369 MB |

고른 모델: **NLLB-600M**
규칙: Whisper large-v3와 함께 올린 상태에서 남은 메모리 ≥ 500 MB, 문장당 ≤ 0.5초, 그중 작은 순으로 DeepL과 chrF 차이 ≤ 3점인 첫 후보(없으면 chrF 최고).

Tatoeba 일본어→한국어 300문장 (CC BY 2.0 FR). GPU: NVIDIA GeForce RTX 4060 Ti, 측정일 2026-11-30.

알려진 한계:
- Tatoeba 문장은 서로 독립이라 앱의 맥락(직전 3문장) 효과는 재지 않는다.
- 정답 번역이 하나뿐이라 맞는 다른 표현도 감점된다.
- 시간은 Whisper를 올려 둔 상태에서 번역만 잰 값이다(DeepL은 네트워크 왕복 포함).
