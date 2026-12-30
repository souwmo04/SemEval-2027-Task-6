"""Agreement over what was heard and what was seen (Task 1, spoken dev questions).

Each (transcript, image size) pair has its own scored answers. A pair's answers are weighted by how sure the speech
model is of that transcript, then the answer with the best expected task metric over all pairs is chosen.
Compared with using the best transcript only. Settings are chosen by 5-fold cross-validation.

    python src/heard_agree.py            # needs the files from heard_dev.sh
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from agree import f1_table, pick, read, weights
from common import OUT, heard_versions, load_rows, load_spoken

ADAPTER, BASE = "lora_4b_r2", ("full768", "full1152")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    gold = {r["id"]: r["answer"] for r in load_rows("dev")}
    rows = {r["id"]: r for r in load_spoken("dev")}
    seen = {(v, 1): read("dev", ADAPTER, v, True) for v in BASE}
    for h in range(2, 6):
        for v in BASE:
            seen[v, h] = read("dev", ADAPTER, f"{v}_h{h}", True)
    ids = [i for i in gold if all(i in seen[v, 1] for v in BASE)]
    print(f"{len(ids)} of {len(gold)} questions")
    speech = {i: [s for _, s in heard_versions(rows[i])] for i in ids}
    pairs = set()
    for i in ids:
        texts = {a for d in seen.values() for a, _ in d.get(i, []) if a} | {"না"}
        pairs |= set(itertools.product(texts, texts)) | {(a, gold[i]) for a in texts}
    f1 = f1_table(pairs)

    # The score per clip is a mean over tokens, so its scale is small: `hear` is the temperature on it.
    def joint(i: str, most: int, hear: float, temp: float) -> dict[str, float]:
        s = speech[i][:most]
        p = [math.exp((x - s[0]) / hear) for x in s]
        total: dict[str, float] = {}
        for h, q in enumerate(p, 1):
            views = [seen[v, h] for v in BASE if (v, h) in seen]
            w = weights(views, i, temp)
            norm = sum(w.values()) or 1.0
            for a, x in w.items():
                total[a] = total.get(a, 0.0) + q * x / norm
        return total

    # (transcripts used, speech temperature, answer temperature); the first group is the best-transcript baseline
    base = [(1, 1.0, t) for t in (1.0, 2.0, 4.0)]
    grid = base + [(n, h, t) for n in (2, 3, 5) for h in (0.01, 0.03, 0.1, 1.0) for t in (1.0, 2.0, 4.0)]
    choice = {c: {i: pick(joint(i, *c), f1, True) for i in ids} for c in grid}
    val = {c: {i: f1[choice[c][i], gold[i]] for i in ids} for c in grid}
    mean = lambda d, keys: sum(d[k] for k in keys) / len(keys)
    greedy = mean({i: f1[max(seen["full768", 1][i], key=lambda x: x[1])[0] or "না", gold[i]] for i in ids}, ids)
    print(f"{greedy:.4f}  best transcript, 768 px, top answer")
    for c in sorted(grid, key=lambda c: -mean(val[c], ids))[:12]:
        print(f"{mean(val[c], ids):.4f}  transcripts={c[0]} speech_temp={c[1]} answer_temp={c[2]}")
    for name, keep in (("best transcript only", lambda k: k[1] == 1), ("all transcripts", lambda k: True)):
        top = sum(max(f1[a, gold[i]] for k, d in seen.items() if keep(k) for a, _ in d.get(i, []) if a)
                  for i in ids) / len(ids)
        print(f"{top:.4f}  best possible answer in the list, {name}")

    order = ids[:]
    random.Random(13).shuffle(order)
    folds = [order[k::5] for k in range(5)]

    def crossval(options):
        got = {}
        for fold in folds:
            rest = [i for f in folds if f is not fold for i in f]
            best = max(options, key=lambda c: mean(val[c], rest))
            print("  fold setting", best)
            got |= {i: (val[best][i], choice[best][i]) for i in fold}
        return got

    a, b = crossval(base), crossval(grid)
    diff = [b[i][0] - a[i][0] for i in ids]
    rng = random.Random(1)
    boot = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(2000))
    print(f"cross-validated: best transcript {sum(x for x, _ in a.values()) / len(ids):.4f}, heard and seen "
          f"{sum(x for x, _ in b.values()) / len(ids):.4f}, change {sum(diff) / len(diff):+.4f} "
          f"(95% bootstrap {boot[50]:+.4f} to {boot[1949]:+.4f}), answers changed {sum(a[i][1] != b[i][1] for i in ids)}")
    with (OUT / "dev_spoken_heard_agree.jsonl").open("w", encoding="utf-8") as fh:
        for i in ids:
            fh.write(json.dumps({"id": i, "answer": b[i][1]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
