"""LoRA fine-tuning of a local Qwen3.5 model on the Bangla training split.

    python src/train.py --model 4b --steps 4 --name smoke     # memory and speed test
    python src/train.py --model 4b --max-minutes 240 --name r1
    python src/train.py --model 4b --name r2 --init lora_4b_r1 --exclude unseen --sides 640 768 1024 --epochs 2

--init continues from the weights of a trained adapter with a fresh learning-rate schedule.
--exclude leaves out the rows that the answer picker learns from.
--sides draws a random image size per example, so that the views used at inference agree better.

Dev is never trained on. Checkpoints are written regularly (only the small LoRA
adapter plus optimiser state), and a stopped run resumes with the same command.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from answer import NEED_MIB, build, make_inputs
from common import OUT, ImageStore, free_gpu_mib, load_rows

TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj)"


def example(processor, images, row, max_side, end_id):
    """Prompt exactly as at inference, then the answer. Loss is on the answer only."""
    import torch
    batch = make_inputs(processor, images.open(row), row["question"], max_side)
    ids = processor.tokenizer(row["answer"].strip(), add_special_tokens=False)["input_ids"][:64] + [end_id]
    answer = torch.tensor([ids])
    length = batch["input_ids"].shape[1]
    for key, value in list(batch.items()):
        if torch.is_tensor(value) and value.dim() == 2 and value.shape == (1, length):
            if key == "input_ids":
                extra = answer
            else:                       # attention mask -> 1, token type ids -> 0 (text)
                extra = torch.full((1, len(ids)), 1 if key == "attention_mask" else 0, dtype=value.dtype)
            batch[key] = torch.cat([value, extra], dim=1)
    return batch, answer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(NEED_MIB), default="4b")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--steps", type=int, help="optimiser steps; overrides --epochs")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-side", type=int, default=768)
    ap.add_argument("--sides", type=int, nargs="+", help="random image size per example; overrides --max-side")
    ap.add_argument("--init", help="adapter folder under outputs/ to start from")
    ap.add_argument("--exclude", help="split in data/rows whose ids are left out")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--max-minutes", type=float, default=300)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if free_gpu_mib() < NEED_MIB[args.model]:
        sys.exit(f"GPU is busy: {free_gpu_mib()} MiB free. Nothing started.")

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    torch.manual_seed(args.seed)

    run = OUT / f"lora_{args.model}_{args.name}"
    run.mkdir(parents=True, exist_ok=True)
    images = ImageStore("train")
    dev_ids = {r["id"] for r in load_rows("dev")}
    if args.exclude:
        dev_ids |= {r["id"] for r in load_rows(args.exclude)}
    rows = [r for r in load_rows("train") if images.has(r) and r["id"] not in dev_ids]
    order = []
    for epoch in range(math.ceil(args.epochs) + 1):
        block = list(range(len(rows)))
        random.Random(args.seed + epoch).shuffle(block)
        order += block
    total = args.steps or int(len(rows) * args.epochs / args.accum)
    print(f"{len(rows)} training rows, {total} optimiser steps of {args.accum}", flush=True)

    model, processor = build(args.model)
    state_file, step = run / "state.pt", 0
    if state_file.exists():
        model = PeftModel.from_pretrained(model, str(run), is_trainable=True)
    elif args.init:
        model = PeftModel.from_pretrained(model, str(OUT / args.init), is_trainable=True)
        print(f"started from {args.init}")
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, target_modules=TARGETS))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    warm = max(1, int(total * 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
    if state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step = state["step"]
        print(f"resumed at step {step}")

    def save():
        model.save_pretrained(str(run))
        part = run / "state.part"
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, part)
        part.replace(state_file)

    end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    log = (run / "log.jsonl").open("a", encoding="utf-8")
    start, first, recent = time.time(), step, []
    while step < total:
        for k in range(args.accum):
            pos = step * args.accum + k
            row = rows[order[pos % len(order)]]
            side = random.Random(f"{args.seed}-{pos}").choice(args.sides) if args.sides else args.max_side
            batch, answer = example(processor, images, row, side, end_id)
            batch, answer = batch.to(model.device), answer.to(model.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch, logits_to_keep=answer.shape[1] + 1).logits
            loss = F.cross_entropy(logits[0, :-1].float(), answer[0])
            (loss / args.accum).backward()
            recent.append(loss.item())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            sys.exit(f"non-finite gradient at step {step}; last saved checkpoint is intact")
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        minutes = (time.time() - start) / 60
        if step % 10 == 0 or step == total or args.steps:
            line = {"step": step, "loss": round(sum(recent) / len(recent), 4),
                    "sec_per_step": round(minutes * 60 / (step - first), 2),
                    "peak_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)}
            recent = []
            print(line, flush=True)
            log.write(json.dumps(line) + "\n")
            log.flush()
        if step % args.save_every == 0:
            save()
        if minutes > args.max_minutes:
            print("time limit reached")
            break
    save()
    print(f"saved {run} at step {step}/{total}")


if __name__ == "__main__":
    main()
