"""Pick one answer per question from candidates of several image views.

    python src/agree.py --views full768 full1152 region --name agree

Minimum-Bayes-risk choice: the winner is the candidate with the highest expected
BERTScore F1 against all candidates, weighted by their model probability. The
encoder is the official one. On dev, the settings (temperature, view set) are
chosen by 2-fold cross-validation, so the reported gain is not tuned on the items
it is measured on. The question's gold answer is never used in the choice itself.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
from common import OUT, load_rows
from score import ENCODER


def read(split: str, adapter: str, view: str, spoken: bool) -> dict[str, list]:
    path = OUT / f"cand_{'spoken_' if spoken else ''}{split}_{adapter}_{view}.jsonl"
    rows = (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())
    return {r["id"]: r["cands"] for r in rows}


def f1_table(pairs: set[tuple[str, str]]) -> dict[tuple[str, str], float]:
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type=str(ENCODER), num_layers=17, batch_size=64, idf=False, lang=None,
                        rescale_with_baseline=False, use_fast_tokenizer=True)
    scorer._tokenizer.model_max_length = 512
    pairs = sorted(pairs)
    f1 = scorer.score([a for a, _ in pairs], [b for _, b in pairs])[2]
    return dict(zip(pairs, f1.tolist()))


def weights(views: list[dict], rid: str, temp: float) -> dict[str, float]:
    total: dict[str, float] = {}
    for view in views:
        cands = [(a, s) for a, s in view.get(rid, []) if a]
        if not cands:
            continue
        top = max(s for _, s in cands)
        w = [math.exp((s - top) / temp) for _, s in cands]
        for (a, _), x in zip(cands, w):
            total[a] = total.get(a, 0.0) + x / sum(w)
    return total


def pick(w: dict[str, float], f1: dict, mbr: bool) -> str:
    if not w:
        return "না"                      # an empty answer scores 0, so always say something
    if not mbr:
        return max(w, key=w.get)
    return max(w, key=lambda a: sum(p * f1[a, b] for b, p in w.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="lora_4b_r1")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--views", nargs="+", required=True)
    ap.add_argument("--spoken", action="store_true", help="Task 1 candidates")
    ap.add_argument("--name", default="agree")
    ap.add_argument("--fixed", help="JSON settings to apply, e.g. for splits without answers")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    rows = load_rows(args.split)
    data = {v: read(args.split, args.adapter, v, args.spoken) for v in args.views}
    ids = [r["id"] for r in rows if r["id"] in data[args.views[0]]]
    gold = {r["id"]: r.get("answer") for r in rows}
    pairs = set()
    for rid in ids:
        texts = {a for v in data.values() for a, _ in v.get(rid, []) if a} | {"না"}
        pairs |= set(itertools.product(texts, texts))
        if gold[rid]:
            pairs |= {(a, gold[rid]) for a in texts}
    print(f"{len(ids)} questions, {len(pairs)} pairs")
    f1 = f1_table(pairs)

    def choose(cfg, rid):
        return pick(weights([data[v] for v in cfg["views"]], rid, cfg["temp"]), f1, cfg["mbr"])

    if args.fixed:
        final = {rid: choose(json.loads(args.fixed), rid) for rid in ids}
    else:
        sets = [args.views[:1]] + [[args.views[0], *c] for k in range(1, len(args.views))
                                   for c in itertools.combinations(args.views[1:], k)]
        grid = [{"views": s, "temp": t, "mbr": m} for s in sets for m in (False, True)
                for t in ((1.0,) if not m else (0.5, 1.0, 2.0, 4.0))]
        val = [{rid: f1[choose(c, rid), gold[rid]] for rid in ids} for c in grid]
        mean = lambda d, keys: sum(d[k] for k in keys) / len(keys)
        for c, d in zip(grid, val):
            print(f"{mean(d, ids):.4f}  {'+'.join(c['views']):28} mbr={c['mbr']!s:5} temp={c['temp']}")
        oracle = sum(max(f1[a, gold[r]] for v in data.values() for a, _ in v.get(r, []) if a) for r in ids) / len(ids)
        print(f"{oracle:.4f}  oracle (best candidate in the list; upper limit, not a system)")
        order = ids[:]
        random.Random(13).shuffle(order)
        halves, final = (order[::2], order[1::2]), {}
        for fit, use in (halves, halves[::-1]):
            best = max(range(len(grid)), key=lambda i: mean(val[i], fit))
            print("fold setting:", grid[best])
            final |= {rid: choose(grid[best], rid) for rid in use}
        diff = [f1[final[r], gold[r]] - val[0][r] for r in ids]
        rng = random.Random(1)
        boot = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(2000))
        print(f"cross-validated {sum(f1[final[r], gold[r]] for r in ids) / len(ids):.4f}, change vs single view "
              f"{sum(diff) / len(diff):+.4f} (95% bootstrap {boot[50]:+.4f} to {boot[1949]:+.4f})")
    out = OUT / f"{args.split}_{args.name}.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for rid in ids:
            fh.write(json.dumps({"id": rid, "answer": final[rid]}, ensure_ascii=False) + "\n")
    print("written", out)


if __name__ == "__main__":
    main()
