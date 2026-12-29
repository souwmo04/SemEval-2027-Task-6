"""Training rows that adapter r1 never saw: the tail of the shuffled order after its last step.

The answer picker learns from these, because on rows the adapter was trained on its
candidates look better than they will on new questions. Writes data/rows/unseen_bn.jsonl.
"""
import json
import random

from common import OUT, ROWS, ImageStore, load_rows

STEP, ACCUM, SEED = 934, 8, 13          # r1: last step, accumulation and seed, as in train.py

log = [json.loads(l) for l in (OUT / "lora_4b_r1" / "log.jsonl").open(encoding="utf-8")]
assert max(l["step"] for l in log) == STEP // 10 * 10, "log does not match the assumed last step"
images, dev = ImageStore("train"), load_rows("dev")
dev_ids = {r["id"] for r in dev}
rows = [r for r in load_rows("train") if images.has(r) and r["id"] not in dev_ids]
order = list(range(len(rows)))
random.Random(SEED).shuffle(order)
seen, unseen = [rows[i] for i in order[:STEP * ACCUM]], [rows[i] for i in order[STEP * ACCUM:]]
shared = {r["image"] for r in unseen} & ({r["image"] for r in seen} | {r["image"] for r in dev})
print(f"{len(rows)} usable, {len(seen)} seen, {len(unseen)} unseen; images shared with seen rows or dev: {len(shared)}")
assert not shared
with (ROWS / "unseen_bn.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
    fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in unseen)
