"""Train the way we answer: raise the expected task score of the pooled, agreed answer.

    python src/candidates.py --adapter lora_4b_r2 --split unseen --view full768     # answer lists first
    python src/candidates.py --adapter lora_4b_r2 --split unseen --view full1152
    python src/pool_train.py --prepare                       # BERTScore of all pairs, then exits
    python src/pool_train.py --loss pool --name pool         # the idea
    python src/pool_train.py --loss ce --name ce             # control: same rows, steps and views, usual loss
    python src/pool_train.py --loss single --name single     # control: score training, each view on its own

For each question, the answers found in both image sizes (plus the gold answer) form one list. With
p = mean over views of softmax(log P / 2), the same weights as agree.py, the rule scores answer a by
U(a) = sum_b p(b) F1(a, b). A softmax over U replaces its argmax, and the loss is minus the expected
reward of that choice, plus `anchor` times the usual loss on the gold answer.
The reward is F1 against gold, stretched to 0..1 within the question, because raw BERTScore gives
wrong answers almost the same score as right ones.

Memory: log-probabilities are first computed without gradients, the loss gives one coefficient per
(view, answer), and then each answer is run again on its own with gradients. Only the answers with
the largest coefficients are run (--passes), so the gradient is a truncated one.
Learns only from data/rows/unseen_bn.jsonl, which adapter r2 never saw. Dev is never used here.
Resumes if stopped.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from common import OUT, ImageStore, free_gpu_mib, load_rows

VIEWS = {"full768": 768, "full1152": 1152}
TEMP = 2.0                               # as fixed in agree.py
PAIRS = OUT / "pool_f1.json"


def answer_lists(adapter: str) -> dict[str, dict]:
    """id -> {"answers": [gold, ...], "views": [set of answers found in that view, ...]}"""
    from agree import read
    data = [read("unseen", adapter, v, False) for v in VIEWS]
    out = {}
    for row in load_rows("unseen"):
        if not all(row["id"] in d for d in data):
            continue
        gold = row["answer"].strip()
        views = [list(dict.fromkeys(a for a, _ in d[row["id"]] if a)) for d in data]
        out[row["id"]] = {"answers": list(dict.fromkeys([gold, *itertools.chain(*views)])), "views": views}
    return out


def objective(lp, table, kind: str, tau: float):
    """Loss from log-probabilities lp[view, answer]; answer 0 is gold. table[a, b] = F1."""
    import torch
    reward = table[:, 0]
    reward = (reward - reward.min()) / (reward.max() - reward.min()).clamp_min(1e-4)

    def expected(p):
        return (torch.softmax(table @ p / tau, 0) * reward).sum()
    probs = torch.softmax(lp / TEMP, 1)
    if kind == "pool":
        return -expected(probs.mean(0))
    return -torch.stack([expected(p) for p in probs]).mean()        # "single"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=["pool", "single", "ce"], default="pool")
    ap.add_argument("--name")
    ap.add_argument("--init", default="lora_4b_r2")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--steps", type=int, help="stop after this many optimiser steps (memory and speed test)")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--anchor", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--passes", type=int, default=3, help="gradient passes on answers other than gold")
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-minutes", type=float, default=480)
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    lists = answer_lists(args.init)

    if args.prepare:
        from agree import f1_table
        pairs = set()
        for item in lists.values():
            pairs |= set(itertools.product(item["answers"], item["answers"]))
        f1 = f1_table(pairs)
        nested: dict[str, dict] = {}
        for (a, b), v in f1.items():
            nested.setdefault(a, {})[b] = round(v, 5)
        PAIRS.write_text(json.dumps(nested, ensure_ascii=False), encoding="utf-8")
        found = sum(any(i["answers"][0] in v for v in i["views"]) for i in lists.values())
        print(f"{len(lists)} questions, {len(pairs)} pairs, gold answer in the lists: {found}")
        return
    if not args.name:
        sys.exit("--name is needed")
    if free_gpu_mib() < 6500:
        sys.exit(f"GPU is busy: {free_gpu_mib()} MiB free. Nothing started.")

    import torch
    from peft import PeftModel
    from answer import build
    from train import example
    torch.manual_seed(args.seed)
    f1 = json.loads(PAIRS.read_text(encoding="utf-8"))
    images = ImageStore("train")
    rows = [r for r in load_rows("unseen") if r["id"] in lists]
    order = []
    for epoch in range(math.ceil(args.epochs)):
        block = list(range(len(rows)))
        random.Random(args.seed + epoch).shuffle(block)
        order += block
    total = int(len(rows) * args.epochs / args.accum)
    stop = min(total, args.steps or total)

    run = OUT / f"lora_4b_{args.name}"
    run.mkdir(parents=True, exist_ok=True)
    state_file, step = run / "state.pt", 0
    model, processor = build("4b")
    model = PeftModel.from_pretrained(model, str(run if state_file.exists() else OUT / args.init), is_trainable=True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    for m in model.modules():                 # both passes must see the same model
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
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

    def logprob(row, answer, side):
        """Sum of log-probabilities of the answer and its end token, and the token count."""
        batch, ids = example(processor, images, {**row, "answer": answer}, side, end_id)
        batch, ids = batch.to(model.device), ids.to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch, use_cache=False, logits_to_keep=ids.shape[1] + 1).logits
        lp = torch.log_softmax(logits[0, :-1].float(), -1).gather(1, ids[0, :, None])
        return lp.sum(), ids.shape[1]

    log = (run / "log.jsonl").open("a", encoding="utf-8")
    start, first, recent, passes = time.time(), step, [], 0
    print(f"{len(rows)} rows, {total} optimiser steps of {args.accum}, loss {args.loss}", flush=True)
    while step < stop:
        for k in range(args.accum):
            row = rows[order[step * args.accum + k]]
            answers = lists[row["id"]]["answers"]
            coef = {(v, 0): 0.0 for v in range(len(VIEWS))}
            value = 0.0
            if args.loss != "ce" and len(answers) > 1:
                with torch.no_grad():
                    lp = torch.stack([torch.stack([logprob(row, a, side)[0] for a in answers])
                                      for side in VIEWS.values()])
                lp.requires_grad_(True)
                table = torch.tensor([[f1[a][b] for b in answers] for a in answers], device=lp.device)
                loss = objective(lp, table, args.loss, args.tau)
                grad = torch.autograd.grad(loss, lp)[0].tolist()
                value = loss.item()
                for v in range(len(VIEWS)):
                    coef[v, 0] = grad[v][0]
                others = [((v, a), grad[v][a]) for v in range(len(VIEWS)) for a in range(1, len(answers))]
                others.sort(key=lambda x: -abs(x[1]))
                coef |= {key: g for key, g in others[:args.passes] if abs(g) > 1e-3}
            for (v, a), g in coef.items():
                lp_grad, n = logprob(row, answers[a], list(VIEWS.values())[v])
                weight = g - (args.anchor / n / len(VIEWS) if a == 0 else 0.0)
                (weight * lp_grad / args.accum).backward()
                passes += 1
            recent.append(value)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            sys.exit(f"non-finite gradient at step {step}; last saved checkpoint is intact")
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        step += 1
        minutes = (time.time() - start) / 60
        if step % 5 == 0 or step == stop:
            line = {"step": step, "loss": round(sum(recent) / len(recent), 4), "norm": round(norm.item(), 3),
                    "sec_per_step": round(minutes * 60 / (step - first), 1),
                    "passes_per_question": round(passes / (step - first) / args.accum, 2),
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
