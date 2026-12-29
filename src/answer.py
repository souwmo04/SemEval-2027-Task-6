"""Zero-shot baseline for Task 2 (image + written Bangla question).

    python src/answer.py --model 4b --limit 20      # smoke test
    python src/answer.py --model 4b                 # all of dev, resumes if stopped

Uses only local open-weight models. It refuses to start while the GPU is busy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"          # never download a model by accident

from common import OUT, ImageStore, free_gpu_mib, load_rows, load_spoken, model_path

NEED_MIB = {"0.8b": 3000, "2b": 4000, "4b": 5500}     # estimates, 4-bit for 2b and 4b
PROMPT = ("ছবিটি ভালো করে দেখে প্রশ্নের উত্তর দিন। উত্তর বাংলায় এবং যতটা সম্ভব সংক্ষিপ্ত হবে, "
          "সাধারণত এক থেকে তিন শব্দ। শুধু উত্তরটি লিখুন, কোনো ব্যাখ্যা নয়।\n\nপ্রশ্ন: {question}")


def build(name: str):
    import torch
    # The optional `fla` kernels need a C compiler that this laptop lacks. Use the
    # PyTorch fallback instead, for this process only.
    import transformers.utils.import_utils as iu
    iu.is_flash_linear_attention_available = lambda: False
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    path = str(model_path(name))
    quant = None
    if name != "0.8b":
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                   bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quant)
    processor = AutoProcessor.from_pretrained(path)
    # The shipped config stops only at <|endoftext|>, but a chat answer ends at <|im_end|>.
    # Without this the model starts an invented next turn ("user") after its answer.
    model.generation_config.eos_token_id = [processor.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                                            processor.tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    model.generation_config.pad_token_id = processor.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    return model.eval(), processor


def make_inputs(processor, image, question: str, max_side: int):
    image = image.copy()
    image.thumbnail((max_side, max_side))
    chat = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": PROMPT.format(question=question)}]}]
    return processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=True,
                                         return_dict=True, return_tensors="pt",
                                         enable_thinking=False)


def clean(text: str) -> str:
    text = text.split("</think>")[-1].strip()
    lines = text.splitlines()
    return lines[0].removeprefix("উত্তর:").strip().rstrip("।").strip() if lines else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(NEED_MIB), default="4b")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--adapter", help="folder name under outputs/ of a trained LoRA adapter")
    ap.add_argument("--spoken", action="store_true", help="Task 1: use the transcripts from listen.py")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    free = free_gpu_mib()
    if free < NEED_MIB[args.model]:
        sys.exit(f"GPU is busy: {free} MiB free, about {NEED_MIB[args.model]} MiB needed. Nothing started.")

    rows, images = (load_spoken if args.spoken else load_rows)(args.split)[:args.limit], ImageStore(args.split)
    tag = ("spoken_" if args.spoken else "") + (args.adapter or f"zeroshot_{args.model}")
    out = OUT / f"{args.split}_{tag}_{args.max_side}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} already answered, {len(todo)} to do")
    if not todo:
        return

    import torch
    model, processor = build(args.model)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(OUT / args.adapter)).eval()
    start = time.time()
    with out.open("a", encoding="utf-8") as fh, torch.inference_mode():
        for n, row in enumerate(todo, 1):
            inputs = make_inputs(processor, images.open(row), row["question"], args.max_side).to(model.device)
            gen = model.generate(**inputs, max_new_tokens=32, do_sample=False)
            text = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            fh.write(json.dumps({"id": row["id"], "answer": clean(text)}, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 20 == 0 or n == len(todo):
                print(f"{n}/{len(todo)}  {(time.time() - start) / n:.2f}s per item", flush=True)


if __name__ == "__main__":
    main()
