"""Quick look at a prediction file: loose exact match overall and per answer type.

    python src/show.py outputs/<file>.jsonl [--rows 20]
"""
import argparse
import json
import sys
from collections import defaultdict

from common import answer_type, load_rows, normalise

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--rows", type=int, default=0)
args = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
gold = {r["id"]: r for r in load_rows("dev")}
hits = defaultdict(list)
with open(args.file, encoding="utf-8") as fh:
    for n, line in enumerate(fh):
        p = json.loads(line)
        g = gold[p["id"]]["answer"]
        ok = normalise(g) == normalise(p["answer"])
        hits[answer_type(g)].append(ok)
        if n < args.rows:
            print("OK " if ok else "-- ", "gold:", g, "| pred:", p["answer"])
every = [h for v in hits.values() for h in v]
print(f"all {sum(every)}/{len(every)} = {sum(every) / len(every):.3f}")
for t, v in sorted(hits.items()):
    print(f"  {t:9} {sum(v)}/{len(v)} = {sum(v) / len(v):.3f}")
