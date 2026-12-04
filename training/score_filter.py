"""자막 줄이 서로 안 맞는 쌍을 원본 모델 점수로 거른다 (학습용 venv에서 실행).

원본 NLLB가 일본어를 보고 한국어 정답을 낼 확률(토큰당 평균 손실)을 재서, 가장 잘 맞는 비율만 남긴다.
실행 예:
  set HF_HOME=%USERPROFILE%/call-translator-train/hf_home
  %USERPROFILE%/call-translator-train/venv/Scripts/python training/score_filter.py \
      --data %USERPROFILE%/call-translator-train/data --keep 0.7
결과: <data>/filtered/train.jsonl, dev.jsonl (기준값은 학습 데이터에서 정하고 개발용에도 똑같이 적용)
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.models.m2m_100.modeling_m2m_100 import shift_tokens_right

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.prepare_data import score_threshold  # noqa: E402
from training.train import BASE, MAX_LEN, _read  # noqa: E402


@torch.no_grad()
def score(rows: list[dict], tok, model, batch: int) -> list[float]:
    out = []
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        enc = tok([r["ja"] for r in part], text_target=[r["ko"] for r in part], max_length=MAX_LEN,
                  truncation=True, padding=True, return_tensors="pt").to("cuda")
        labels = enc.pop("labels")
        labels[labels == tok.pad_token_id] = -100
        # labels를 넘기면 모델이 손실을 한 번 더 계산해 메모리를 두 배로 쓴다 — 디코더 입력만 직접 만든다
        dec = shift_tokens_right(labels, tok.pad_token_id, model.config.decoder_start_token_id)
        logits = model(**enc, decoder_input_ids=dec).logits
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2).float(), labels, reduction="none")
        mask = labels != -100
        out += (nll.sum(1) / mask.sum(1)).tolist()
        if i // batch % 500 == 0:
            print(f"{i + len(part):,}/{len(rows):,}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--keep", type=float, default=0.5)  # 0.7 경계 쌍은 대부분 안 맞았음
    ap.add_argument("--batch", type=int, default=16)  # 64는 어휘 25만 개 logits로 8GB를 넘겨 RAM으로 넘친다
    args = ap.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(BASE, src_lang="jpn_Jpan", tgt_lang="kor_Hang")
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE, dtype=torch.bfloat16).cuda().eval()
    train, dev = _read(args.data / "train.jsonl"), _read(args.data / "dev.jsonl")
    cache = args.data / "scores.json"  # 기준만 바꿔 다시 거를 때 12분 재채점을 건너뛴다
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else None
    if cached and (cache.stat().st_mtime > (args.data / "train.jsonl").stat().st_mtime):  # 데이터를 다시 만들면 무효
        train_s, dev_s = cached
    else:
        train_s, dev_s = score(train, tok, model, args.batch), score(dev, tok, model, args.batch)
        cache.write_text(json.dumps([train_s, dev_s]), encoding="utf-8")
    t = score_threshold(train_s, args.keep)
    out = args.data / "filtered"
    out.mkdir(exist_ok=True)
    for name, rows, scores in (("train", train, train_s), ("dev", dev, dev_s)):
        kept = [r for r, s in zip(rows, scores) if s <= t]
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        print(f"{name}: {len(kept):,}/{len(rows):,}쌍 남김")
    # 경계 근처를 눈으로 확인할 수 있게 남긴다(OneDrive 밖 데이터 폴더, 커밋 안 함)
    near = sorted(zip(train_s, train), key=lambda x: abs(x[0] - t))[:20]
    (out / "near_threshold.txt").write_text(
        "\n".join(f"{s:.2f} {r['ja']} → {r['ko']}" for s, r in near), encoding="utf-8")
    line = (f"\n원본 모델 점수 거르기: 토큰당 평균 손실 ≤ {t:.2f} (학습 데이터의 좋은 쪽 {args.keep:.0%}) → "
            f"학습 {sum(s <= t for s in train_s):,}쌍, 개발용 {sum(s <= t for s in dev_s):,}쌍.\n")
    with open(ROOT / "evaluation" / "finetune_data_stats.md", "a", encoding="utf-8") as f:
        f.write(line)
    print(line)


if __name__ == "__main__":
    main()
