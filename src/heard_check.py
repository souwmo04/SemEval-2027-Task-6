"""Follow-up to heard_agree.py: one image size only (fair), and only the clips whose best transcript is wrong."""
import itertools, math, random, sys
sys.path.insert(0, "src")
from agree import f1_table, pick, read, weights
from common import heard_versions, load_rows, load_spoken, normalise

sys.stdout.reconfigure(encoding="utf-8")
A = "lora_4b_r2"
gold = {r["id"]: r for r in load_rows("dev")}
heard = {r["id"]: heard_versions(r) for r in load_spoken("dev")}
S = [read("dev", A, "full768" + (f"_h{h}" if h > 1 else ""), True) for h in range(1, 6)]
wide = read("dev", A, "full1152", True)
W = [read("dev", A, v, False) for v in ("full768", "full1152")]
pairs = set()
for i, r in gold.items():
    t = {a for d in [*S, wide, *W] for a, _ in d.get(i, []) if a}
    pairs |= set(itertools.product(t, t)) | {(a, r["answer"]) for a in t}
f1 = f1_table(pairs)

def joint(i, most, hear, both):
    s = [x for _, x in heard[i][:most]]
    total = {}
    for h, x in enumerate(s):
        q = math.exp((x - s[0]) / hear)
        w = weights([S[h], wide] if both and h == 0 else [S[h]], i, 2.0)
        n = sum(w.values()) or 1
        for a, p in w.items():
            total[a] = total.get(a, 0) + q * p / n
    return total

def scores(fn):
    return {i: f1[pick(fn(i), f1, True), gold[i]["answer"]] for i in gold}

def show(name, a, b, ids):
    d = [b[i] - a[i] for i in ids]
    rng = random.Random(1)
    s = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(2000))
    print(f"{name:52} n={len(d)} {sum(a[i] for i in ids)/len(d):.4f} -> {sum(b[i] for i in ids)/len(d):.4f} "
          f"{sum(d)/len(d):+.4f} ({s[50]:+.4f} to {s[1949]:+.4f})")

ids = list(gold)
wrong = [i for i in ids if normalise(heard[i][0][0]) != normalise(gold[i]["question"])]
fix = [i for i in wrong if any(normalise(t) == normalise(gold[i]["question"]) for t, _ in heard[i])]
written = scores(lambda i: weights(W, i, 2.0))
for both in (False, True):
    one = scores(lambda i: joint(i, 1, 1.0, both))
    size = "768+1152" if both else "768 only"
    show(f"{size}: spoken best transcript vs written question", one, written, ids)
    for hear in (0.01, 0.1):
        many = scores(lambda i: joint(i, 5, hear, both))
        show(f"{size}: 1 vs 5 transcripts, speech_temp {hear}, all", one, many, ids)
        show("   best transcript not word-perfect", one, many, wrong)
        show("   ...and a perfect one is in the list", one, many, fix)
