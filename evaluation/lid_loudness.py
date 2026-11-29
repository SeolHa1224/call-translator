r"""Whisper 언어 감지가 소리 크기에 따라 바뀌는지 확인 (README '평가가 찾아낸 버그' 재현).

실행: .venv\Scripts\python -m evaluation.lid_loudness
"""
import collections
from pathlib import Path

import numpy as np

from asr import Recognizer
from evaluation.reazon import load_tiny, read_index

GAINS = (0.05, 0.1, 0.3, 0.5, 1.0)


def main(n: int = 20, seed: int = 5, model: str = "large-v3-turbo"):
    data = Path(__file__).parent / "data"
    idx = read_index(data)
    names = [idx[i][0] for i in np.random.default_rng(seed).choice(len(idx), n, replace=False)]
    utts = load_tiny(data, names)
    m = Recognizer(model)._model
    print(f"일본어 {n}문장, 모델 {model}")
    for g in GAINS:
        c = collections.Counter(m.detect_language((u.audio * g).astype(np.float32))[0] for u in utts)
        print(f"소리 x{g}: {dict(c.most_common())}")


if __name__ == "__main__":
    main()
