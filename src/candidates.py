"""Several candidate answers per question, from several views of the image.

    python src/candidates.py --adapter lora_4b_r1 --view full768 --limit 10
    python src/candidates.py --adapter lora_4b_r1 --view full1152

Views: full768 (as trained), full1152 (more pixels), region (the part of the image
that the question names, e.g. "top right"; questions that name none are skipped).
Images are never flipped, so left/right answers stay valid. Beam search gives the
candidates and their log-probabilities. Resumes if stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"

from answer import NEED_MIB, build, clean, make_inputs
from common import OUT, ImageStore, free_gpu_mib, heard_versions, load_rows, load_spoken

LEFT, RIGHT = r"বাম|বাঁ ?দিক|বাঁ ?পাশ|বাঁয়ে", r"ডান"
TOP, BOTTOM = r"উপরে|ওপরে|শীর্ষ", r"নিচে|নীচে"
FRAME = r"(ছবি|চিত্র|পোস্টার|ব্যানার|ফ্রেম)\S*"


def region(question: str):
    """Fractional crop box (x0, y0, x1, y1) or None. Only for places named relative to the image itself."""
    m = re.search(FRAME, question)
    if not m:
        return None
    near = question[m.start():m.end() + 30]
    x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
    left, right = bool(re.search(LEFT, near)), bool(re.search(RIGHT, near))
    top, bottom = bool(re.search(TOP, near)), bool(re.search(BOTTOM, near))
    if left != right:
        x0, x1 = (0.0, 0.6) if left else (0.4, 1.0)
    if top != bottom:
        y0, y1 = (0.0, 0.6) if top else (0.4, 1.0)
    return None if (x0, y0, x1, y1) == (0.0, 0.0, 1.0, 1.0) else (x0, y0, x1, y1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(NEED_MIB), default="4b")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--view", choices=["full768", "full1152", "region"], required=True)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--spoken", action="store_true", help="Task 1: use the transcripts from listen.py")
    ap.add_argument("--heard", type=int, default=1, help="with --spoken: use the N-th different transcript")
    ap.add_argument("--max-minutes", type=float, default=600)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if free_gpu_mib() < NEED_MIB[args.model]:
        sys.exit(f"GPU is busy: {free_gpu_mib()} MiB free. Nothing started.")

    rows = (load_spoken if args.spoken else load_rows)(args.split)
    if args.heard > 1:
        if not args.spoken:
            sys.exit("--heard needs --spoken")
        rows = [{**r, "question": v[args.heard - 1][0]} for r in rows if len(v := heard_versions(r)) >= args.heard]
    if args.view == "region":
        rows = [r for r in rows if region(r["question"])]
    rows = rows[:args.limit]
    suffix = f"_h{args.heard}" if args.heard > 1 else ""
    out = OUT / f"cand_{'spoken_' if args.spoken else ''}{args.split}_{args.adapter}_{args.view}{suffix}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return

    import torch
    from peft import PeftModel
    images = ImageStore("train" if args.split == "unseen" else args.split)
    model, processor = build(args.model)
    model = PeftModel.from_pretrained(model, str(OUT / args.adapter)).eval()
    side, start = 1152 if args.view == "full1152" else 768, time.time()
    with out.open("a", encoding="utf-8") as fh, torch.inference_mode():
        for n, row in enumerate(todo, 1):
            image = images.open(row)
            if args.view == "region":
                x0, y0, x1, y1 = region(row["question"])
                w, h = image.size
                image = image.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
            inputs = make_inputs(processor, image, row["question"], side).to(model.device)
            # length_penalty 0 makes the returned score the plain sum of log-probabilities.
            gen = model.generate(**inputs, max_new_tokens=32, do_sample=False, num_beams=args.beams,
                                 num_return_sequences=args.beams, length_penalty=0.0,
                                 output_scores=True, return_dict_in_generate=True)
            texts = processor.batch_decode(gen.sequences[:, inputs["input_ids"].shape[1]:],
                                           skip_special_tokens=True)
            cands = [[clean(t), round(s, 4)] for t, s in zip(texts, gen.sequences_scores.tolist())]
            fh.write(json.dumps({"id": row["id"], "cands": cands}, ensure_ascii=False) + "\n")
            fh.flush()
            # Otherwise the cache grows past 8 GB, spills into normal RAM (15 GB once) and slows the laptop.
            torch.cuda.empty_cache()
            if n % 20 == 0 or n == len(todo):
                print(f"{n}/{len(todo)}  {(time.time() - start) / n:.2f}s per item, "
                      f"peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB reserved, "
                      f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB used", flush=True)
            if time.time() - start > args.max_minutes * 60:
                print("time limit reached")
                break


if __name__ == "__main__":
    main()
