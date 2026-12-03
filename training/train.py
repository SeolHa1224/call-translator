"""NLLB-200-distilled-600M을 OpenSubtitles ja→ko로 추가 학습한다 (학습용 venv에서 실행).

실행 예:
  set HF_HOME=%USERPROFILE%/call-translator-train/hf_home
  %USERPROFILE%/call-translator-train/venv/Scripts/python training/train.py \
      --data %USERPROFILE%/call-translator-train/data --out %USERPROFILE%/call-translator-train/out
종료 코드 2: 발산(학습 후 개발용 chrF가 원본보다 낮음).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, TrainerCallback)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.metrics import chrf  # noqa: E402

BASE = "facebook/nllb-200-distilled-600M"
MAX_LEN = 64


def _read(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


class _FreeEvalMemory(TrainerCallback):
    """평가(생성)가 잡아 둔 GPU 메모리를 학습에 돌려준다 — 안 하면 8GB를 넘겨 공유 메모리로 넘쳐 10배 느려졌다."""

    def on_evaluate(self, args, state, control, **kwargs):
        torch.cuda.empty_cache()


class _Pairs(torch.utils.data.Dataset):
    def __init__(self, rows, tok):
        enc = tok([r["ja"] for r in rows], text_target=[r["ko"] for r in rows], max_length=MAX_LEN, truncation=True)
        self.items = [{k: enc[k][i] for k in ("input_ids", "attention_mask", "labels")} for i in range(len(rows))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max_train", type=int)
    ap.add_argument("--max_dev", type=int)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval_steps", type=int, default=2000)
    ap.add_argument("--resume", help="이어서 학습할 체크포인트 폴더(중단된 경우)")
    args = ap.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(BASE, src_lang="jpn_Jpan", tgt_lang="kor_Hang")  # 기본(non-legacy) 방식
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE)
    model.generation_config.forced_bos_token_id = tok.convert_tokens_to_ids("kor_Hang")  # 없으면 엉뚱한 언어로 생성
    model.generation_config.max_length = MAX_LEN
    # 공유 임베딩(= 출력층, 262M)을 얼려 기울기 메모리 약 1GB를 아낀다 — 8GB에 전체 학습을 넣기 위해
    model.model.shared.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"학습 파라미터 {trainable / 1e6:.0f}M / 전체 {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

    train = _Pairs(_read(args.data / "train.jsonl", args.max_train), tok)
    dev = _Pairs(_read(args.data / "dev.jsonl", args.max_dev), tok)
    print(f"학습 {len(train)}쌍, 개발용 {len(dev)}쌍")

    def compute_metrics(p):
        preds, labels = p.predictions, p.label_ids
        preds = [[t for t in seq if t >= 0] for seq in preds]
        labels = [[t if t >= 0 else tok.pad_token_id for t in seq] for seq in labels]
        hyps = tok.batch_decode(preds, skip_special_tokens=True)
        refs = tok.batch_decode(labels, skip_special_tokens=True)
        return {"chrf": chrf(refs, hyps)}

    targs = Seq2SeqTrainingArguments(
        output_dir=str(args.out / "ckpt"), bf16=True, optim="adafactor", learning_rate=1e-4, warmup_steps=500,
        lr_scheduler_type="linear", num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum, per_device_eval_batch_size=8,
        eval_strategy="steps", eval_steps=args.eval_steps, save_steps=args.eval_steps, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="chrf", greater_is_better=True,
        predict_with_generate=True, generation_max_length=MAX_LEN, generation_num_beams=1,
        logging_steps=50, report_to=[], dataloader_num_workers=0)
    trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=train, eval_dataset=dev,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model), compute_metrics=compute_metrics,
                             callbacks=[_FreeEvalMemory()])

    base_file = args.out / "base_chrf.json"  # 이어서 학습할 때 원본 점수를 다시 재지 않는다
    if args.resume and base_file.exists():
        base_chrf = json.loads(base_file.read_text(encoding="utf-8"))
    else:
        base_chrf = trainer.evaluate()["eval_chrf"]
        args.out.mkdir(parents=True, exist_ok=True)
        base_file.write_text(json.dumps(base_chrf), encoding="utf-8")
    print(f"원본 모델 개발용 chrF {base_chrf:.1f}", flush=True)
    torch.cuda.empty_cache()
    trainer.train(resume_from_checkpoint=args.resume)
    best = trainer.state.best_metric or base_chrf
    scores = [{"step": 0, "chrf": base_chrf}] + [
        {"step": h["step"], "chrf": h["eval_chrf"]} for h in trainer.state.log_history if "eval_chrf" in h]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dev_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    trainer.save_model(str(args.out / "best"))
    tok.save_pretrained(str(args.out / "best"))  # 변환기가 이 폴더의 토크나이저를 읽는다
    print(f"최고 개발용 chrF {best:.1f} (원본 {base_chrf:.1f}) → {args.out / 'best'}")
    if best < base_chrf:
        sys.exit(2)


if __name__ == "__main__":
    main()
