"""글자 오류율(CER), 번역 점수(chrF)."""
import unicodedata
from collections import Counter


def normalize(text: str) -> str:
    """전각/반각 통일(NFKC) 뒤 문장부호(P*)·공백(Z*)·제어문자(Cc) 제거 — 표기 차이가 아닌 글자만 비교."""
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if unicodedata.category(c)[0] not in "PZ" and unicodedata.category(c) != "Cc")


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def cer(refs: list[str], hyps: list[str]) -> float:
    """전체 편집거리 합 / 전체 정답 글자 수 (문장별 평균이 아님)."""
    refs, hyps = [normalize(r) for r in refs], [normalize(h) for h in hyps]
    total = sum(map(len, refs))
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / total if total else 0.0


def _ngrams(text: str, n: int) -> Counter:
    return Counter(text[i:i + n] for i in range(len(text) - n + 1))


def chrf(refs: list[str], hyps: list[str], order: int = 6, beta: float = 2.0) -> float:
    """sacrebleu chrF 기본값과 같은 정의: 공백 제외 글자 n-gram(1~6), β=2, 코퍼스 단위로 개수를 더함."""
    stats = [[0, 0, 0] for _ in range(order)]  # n별 (가설 수, 정답 수, 겹친 수)
    for ref, hyp in zip(refs, hyps):
        ref, hyp = "".join(ref.split()), "".join(hyp.split())
        for n in range(1, order + 1):
            r, h = _ngrams(ref, n), _ngrams(hyp, n)
            st = stats[n - 1]
            st[0] += sum(h.values())
            st[1] += sum(r.values())
            st[2] += sum((r & h).values())
    used = [(m / nh, m / nr) for nh, nr, m in stats if nh and nr]
    if not used:
        return 0.0
    p = sum(x for x, _ in used) / len(used)
    r = sum(y for _, y in used) / len(used)
    b2 = beta ** 2
    return 100 * (1 + b2) * p * r / (b2 * p + r) if p + r else 0.0
