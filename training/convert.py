"""학습한 모델을 앱이 쓰는 CTranslate2 int8로 바꾸고, 변환 전후 번역이 같은지 확인한다 (학습용 venv에서 실행).

실행 예:
  %USERPROFILE%/call-translator-train/venv/Scripts/python training/convert.py \
      --model %USERPROFILE%/call-translator-train/out/best --out %USERPROFILE%/call-translator-train/out/nllb-600m-ja-ko-ft-v1 \
      --dev %USERPROFILE%/call-translator-train/data/dev.jsonl
--out 폴더 이름에 nllb가 들어가야 앱이 NLLB 방식으로 읽는다.
"""
import argparse
import json
import sys
from pathlib import Path

import torch  # 먼저 import: torch가 CUDA DLL 폴더를 등록해야 ctranslate2가 cublas를 찾는다
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args(argv)

    import ctranslate2
    ctranslate2.converters.TransformersConverter(str(args.model), copy_files=["tokenizer.json"]).convert(
        str(args.out), quantization="int8", force=True)
    print(f"변환 완료: {args.out}")

    rows = [json.loads(l) for l in args.dev.read_text(encoding="utf-8").splitlines()[:args.n]]
    tok = AutoTokenizer.from_pretrained(str(args.model), src_lang="jpn_Jpan", tgt_lang="kor_Hang")
    hf = AutoModelForSeq2SeqLM.from_pretrained(str(args.model)).cuda().eval()
    with torch.no_grad():
        enc = tok([r["ja"] for r in rows], return_tensors="pt", padding=True).to("cuda")
        out = hf.generate(**enc, num_beams=4, max_length=96,
                          forced_bos_token_id=tok.convert_tokens_to_ids("kor_Hang"))
    hf_hyps = tok.batch_decode(out, skip_special_tokens=True)
    del hf
    torch.cuda.empty_cache()

    from translate import LocalTranslator  # 앱과 같은 코드로 확인
    ct2 = LocalTranslator(str(args.out.resolve()))
    same = 0
    for r, h in zip(rows, hf_hyps):
        c = ct2.translate(r["ja"], "ja", "ko")
        same += h.strip() == c.strip()
        print(f"{'=' if h.strip() == c.strip() else '≠'} {r['ja']}\n   HF : {h}\n   CT2: {c}")
    print(f"일치 {same}/{len(rows)} (원본 모델도 int8 변환 후 10문장 중 5문장만 같음 — 그 정도면 정상, 번역 자체가 망가졌는지만 본다)")


if __name__ == "__main__":
    main()
