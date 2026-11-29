"""글자 오류율(CER)."""
import unicodedata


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
