| 후보 | 저장소 | 라이선스 | chrF | DeepL과 차이 | 문장당 시간(중앙값) | 늘어난 GPU 메모리 | 남은 GPU 메모리 |
|---|---|---|---|---|---|---|---|
| DeepL (기준) | API | — | 47.1 | — | (50문장 묶음, 참고 안 함) | — | — |
| Qwen3-0.6B | `jncraton/Qwen3-0.6B-ct2-int8@2c231d99a62d92312754253a8d1beff62dd502ec` | Apache 2.0 | 13.2 | -33.9 | 0.05초 | 412 MB | 3626 MB |
| NLLB-600M | `JustFrederik/nllb-200-distilled-600M-ct2-int8@302d78f00e6fdb50a1064059df7c392b735e9d05` | CC BY-NC 4.0 (비상업) | 30.9 | -16.2 | 0.05초 | 868 MB | 3174 MB |
| Qwen3-1.7B | `jncraton/Qwen3-1.7B-ct2-int8@4d92852b8d2733fe891aabec779e1d9c8a2f419c` | Apache 2.0 | 24.8 | -22.3 | 0.14초 | 2056 MB | 1982 MB |
| NLLB-1.3B | `JustFrederik/nllb-200-1.3B-ct2-int8@1bc38c391686836b5f0e4a7baaecafd58659a881` | CC BY-NC 4.0 (비상업) | 30.8 | -16.3 | 0.09초 | 1959 MB | 2071 MB |
| Qwen3-4B | `jncraton/Qwen3-4B-Instruct-2507-ct2-int8@ab26c167dd687295980bbfc9f6b696f455b794c4` | Apache 2.0 | 30.6 | -16.5 | 0.29초 | 3659 MB | 364 MB |

고른 모델: **NLLB-600M**
규칙: Whisper large-v3와 함께 올린 상태에서 남은 메모리 ≥ 500 MB, 문장당 ≤ 0.5초, 그중 작은 순으로 DeepL과 chrF 차이 ≤ 3점인 첫 후보(없으면 chrF 최고).

Tatoeba 일본어→한국어 300문장 (CC BY 2.0 FR). GPU: NVIDIA GeForce RTX 4060 Ti, 측정일 2026-11-30.

알려진 한계:
- Tatoeba 문장은 서로 독립이라 앱의 맥락(직전 3문장) 효과는 재지 않는다.
- 정답 번역이 하나뿐이라 맞는 다른 표현도 감점된다.
- 시간은 Whisper를 올려 둔 상태에서 번역만 잰 값이다(DeepL은 네트워크 왕복 포함).
