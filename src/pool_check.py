"""Compare adapters on the written dev questions, with the agreement rule fixed as in agree.py.

    python src/pool_check.py lora_4b_r2 lora_4b_pool lora_4b_ce     # the first one is the reference
"""
import itertools
import os
import random
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
from agree import f1_table, pick, read, weights
from common import load_rows, normalise

VIEWS, TEMP = ["full768", "full1152"], 2.0
sys.stdout.reconfigure(encoding="utf-8")
names = sys.argv[1:]
data = {n: [read("dev", n, v, False) for v in VIEWS] for n in names}
gold = {r["id"]: r["answer"] for r in load_rows("dev")}
ids = [i for i in gold if all(i in d for views in data.values() for d in views)]
pairs = set()
for i in ids:
    for views in data.values():
        texts = {a for d in views for a, _ in d[i] if a} | {"না"}
        pairs |= set(itertools.product(texts, texts)) | {(a, gold[i]) for a in texts}
f1 = f1_table(pairs)
print(f"{len(ids)} of {len(gold)} dev questions")


def interval(diff):
    rng = random.Random(1)
    boot = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(4000))
    return f"{sum(diff) / len(diff):+.4f} (95% bootstrap {boot[100]:+.4f} to {boot[3899]:+.4f})"


results = {}
for n in names:
    systems = {"768 px, top answer": {i: max(data[n][0][i], key=lambda c: c[1])[0] or "না" for i in ids},
               "agreement": {i: pick(weights(data[n], i, TEMP), f1, True) for i in ids}}
    for kind, picks in systems.items():
        got = results[n, kind] = [f1[picks[i], gold[i]] for i in ids]
        exact = sum(normalise(picks[i]) == normalise(gold[i]) for i in ids)
        line = f"{n:16} {kind:20} {sum(got) / len(got):.4f}  exact {exact}"
        if n != names[0]:
            line += "  change " + interval([a - b for a, b in zip(got, results[names[0], kind])])
        print(line)
if len(names) == 3:
    for kind in ("768 px, top answer", "agreement"):
        print(f"{names[1]} minus {names[2]}, {kind}: "
              + interval([a - b for a, b in zip(results[names[1], kind], results[names[2], kind])]))
