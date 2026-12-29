"""Trained answer picker: predicts each candidate's BERTScore F1 and takes the best one.

    python src/picker.py --test dev                      # learn on unseen training rows, test on dev
    python src/picker.py --test dev --cpu                # leave the GPU alone
    python src/picker.py --apply devtest [--spoken]      # write answers for a split without gold

It learns only from data/rows/unseen_bn.jsonl (see unseen.py), so dev stays a fair test.
Features come from the question, the candidates and their probabilities, never from the gold
answer. The baseline is the agreement rule with the settings already fixed in agree.py.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import re
import sys
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
VIEWS, TEMP = ["full768", "full1152"], 2.0
TYPES = ["colour", "count", "object", "position", "text"]


def group(rid, question, views, f1, prior, route):
    """One feature row per candidate. `views` is a list of candidate lists, one per view."""
    from agree import weights
    from common import answer_type, normalise
    maps = [{rid: v} for v in views]
    w = {t: weights(maps, rid, t) for t in (1.0, TEMP, 4.0)}
    answers = sorted(w[TEMP])
    total = {t: sum(d.values()) or 1.0 for t, d in w.items()}
    norm = Counter()
    for a in answers:                                 # "৪" and "4" support each other
        norm[normalise(a)] += w[1.0][a] / total[1.0]
    mbr = {t: {a: sum(p * f1[a, b] for b, p in w[t].items()) / total[t] for a in answers} for t in w}
    best = {t: max(m.values()) for t, m in mbr.items()}
    entropy = -sum(p / total[1.0] * math.log(p / total[1.0]) for p in w[1.0].values() if p > 0)
    tops = [max(v, key=lambda c: c[1])[0] if v else "" for v in views]
    qwords = set(question.split())
    rows = []
    for a in answers:
        scores = [dict((c, s) for c, s in reversed(v)).get(a) for v in views]
        ranks = [next((i for i, (c, _) in enumerate(v) if c == a), 9) for v in views]
        seen = [s for s in scores if s is not None]
        kind = answer_type(a)
        row = [max(seen), min(seen), len(seen), min(ranks), max(ranks),
               *[s if s is not None else -12.0 for s in scores],
               *[w[t][a] / total[t] for t in w], norm[normalise(a)],
               *[mbr[t][a] for t in w], *[mbr[t][a] - best[t] for t in w],
               sum(t == a for t in tops), float(tops[0] == tops[-1]), entropy, len(answers),
               len(a), len(a.split()), len(question.split()),
               math.log1p(prior[normalise(a)]),
               float(bool(re.search(r"[A-Za-z]", a))), float(bool(re.search(r"[0-9]", a))),
               float(bool(re.search(r"[০-৯]", a))),
               len(set(a.split()) & qwords) / max(1, len(a.split())),
               route.get(kind, 0.0), max(route.values()),
               *[float(kind == t) for t in TYPES], *[route.get(t, 0.0) for t in TYPES]]
        rows.append(row)
    return answers, rows


def models(seed=0):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=[1, 10, 100, 1000])),
        "trees": ExtraTreesRegressor(400, min_samples_leaf=8, max_features=0.4, n_jobs=6, random_state=seed),
        "boost": HistGradientBoostingRegressor(max_iter=150, learning_rate=0.04, max_leaf_nodes=8,
                                               min_samples_leaf=40, l2_regularization=5.0, random_state=seed),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="lora_4b_r1")
    ap.add_argument("--learn", default="unseen")
    ap.add_argument("--test", help="split with answers")
    ap.add_argument("--apply", help="split without answers")
    ap.add_argument("--spoken", action="store_true")
    ap.add_argument("--views", nargs="+", default=VIEWS)
    ap.add_argument("--model", default=None, help="for --apply; default: best in cross-validation on --learn")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    import numpy as np
    from agree import f1_table, read
    from common import OUT, load_rows, load_spoken, normalise
    target = args.test or args.apply
    unseen_ids = {r["id"] for r in load_rows("unseen")}
    prior = Counter(normalise(r["answer"]) for r in load_rows("train") if r["id"] not in unseen_ids)
    router = clean_router(OUT, load_rows("train"), unseen_ids)

    def load(split, spoken):
        rows = (load_spoken if spoken else load_rows)(split)
        data = [read(split, args.adapter, v, spoken) for v in args.views]
        rows = [r for r in rows if all(r["id"] in d for d in data)]
        proba = router.predict_proba([r["question"] for r in rows])
        return [(r, [[c for c in d[r["id"]] if c[0]] for d in data], dict(zip(router.classes_, p)))
                for r, p in zip(rows, proba)]

    sets = {args.learn: load(args.learn, False), target: load(target, args.spoken)}
    gold = {r["id"]: r["answer"] for s in {args.learn, args.test} - {None} for r in load_rows(s)}
    pairs = set()
    for items in sets.values():
        for r, views, _ in items:
            texts = {a for v in views for a, _ in v} | {"না"}
            pairs |= set(itertools.product(texts, texts))
            if r["id"] in gold:
                pairs |= {(a, gold[r["id"]]) for a in texts}
    f1 = cached_f1(pairs, f1_table, OUT / "f1_cache.json")

    def table(items):
        out = []
        for r, views, route in items:
            if any(views):
                out.append((r["id"], *group(r["id"], r["question"], views, f1, prior, route)))
            else:
                out.append((r["id"], ["না"], None))
        return out

    learn, test = table(sets[args.learn]), table(sets[target])
    learn = [g for g in learn if g[2]]

    def fit(name, groups):
        x = np.array([row for _, _, rows in groups for row in rows])
        # Learn the difference from the question's own mean: only the order within a question matters.
        y = np.concatenate([np.array(v := [f1[a, gold[i]] for a in ans]) - np.mean(v) for i, ans, _ in groups])
        weight = np.concatenate([np.full(len(ans), 1 / len(ans)) for _, ans, _ in groups])
        m = models()[name]
        key = {"ridge": "ridgecv__sample_weight"}.get(name, "sample_weight")
        return m.fit(x, y, **{key: weight})

    def score(fitted, groups):
        return {i: (sum(m.predict(np.array(rows)) for m in fitted) if rows else np.zeros(1)) for i, _, rows in groups}

    def take(groups, s):
        return {i: ans[int(np.argmax(s[i]))] for i, ans, _ in groups}

    k_mbr = 5 + len(args.views) + 3 + 1 + 1          # column of the expected F1 at TEMP
    base = lambda groups: {i: ans[int(np.argmax([r[k_mbr] for r in rows]))] if rows else ans[0]
                           for i, ans, rows in groups}
    f = lambda picks: np.array([f1[a, gold[i]] for i, a in picks.items()])
    names = list(models())
    options = [[n] for n in names] + [names]

    # Choose the learner by cross-validation on the learning rows alone.
    order = list(range(len(learn)))
    random.Random(7).shuffle(order)
    folds = [set(order[k::5]) for k in range(5)]
    cv = {tuple(o): {} for o in options}
    for hold in folds:
        a, b = [learn[i] for i in order if i not in hold], [learn[i] for i in hold]
        fitted = {n: fit(n, a) for n in names}
        for o in options:
            cv[tuple(o)] |= take(b, score([fitted[n] for n in o], b))
    print(f"learning rows {len(learn)}; agreement rule {f(base(learn)).mean():.4f}, "
          f"best possible {np.mean([max(f1[a, gold[i]] for a in ans) for i, ans, _ in learn]):.4f}")
    for o, picks in cv.items():
        print(f"  5-fold {'+'.join(o):18} {f(picks).mean():.4f}")
    chosen = args.model.split("+") if args.model else list(max(cv, key=lambda o: f(cv[o]).mean()))
    print("chosen:", "+".join(chosen))
    fitted = {n: fit(n, learn) for n in names}
    final = take(test, score([fitted[n] for n in chosen], test))

    if args.test:
        ref = base(test)
        r = f(ref)
        print(f"\n{target}: {len(test)} questions; agreement rule {r.mean():.4f}, "
              f"best possible {np.mean([max(f1[a, gold[i]] for a in ans) for i, ans, _ in test]):.4f}")
        rng = np.random.default_rng(1)
        pick = rng.integers(0, len(test), (4000, len(test)))
        for o in options:
            d = f(take(test, score([fitted[n] for n in o], test))) - r
            lo, hi = np.percentile(d[pick].mean(1), [2.5, 97.5])
            print(f"  {'+'.join(o):18} {(d + r).mean():.4f}  change {d.mean():+.4f} ({lo:+.4f} to {hi:+.4f})"
                  + ("   <- chosen" if o == chosen else ""))
        exact = lambda p: sum(normalise(a) == normalise(gold[i]) for i, a in p.items())
        print(f"exact match: rule {exact(ref)}, picker {exact(final)}; answers changed "
              f"{sum(final[i] != ref[i] for i in ref)}")
    tag = "spoken_" if args.spoken else ""
    out = OUT / f"{target}_{tag}picker.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"id": i, "answer": a}, ensure_ascii=False) + "\n" for i, a in final.items())
    print("written", out, len(final))


def clean_router(folder, rows, leave_out):
    """Type predictor trained without the picker's learning rows, so it is not overconfident on them."""
    import joblib
    from sklearn.base import clone
    from common import answer_type
    path = folder / "router_seen.joblib"
    if not path.exists():
        rows = [r for r in rows if r["id"] not in leave_out]
        router = clone(joblib.load(folder / "router_bn.joblib"))
        joblib.dump(router.fit([r["question"] for r in rows], [answer_type(r["answer"]) for r in rows]), path)
    return joblib.load(path)


def cached_f1(pairs, compute, path):
    """BERTScore is symmetric in F1 and slow, so pair scores are kept between runs."""
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    key = lambda a, b: json.dumps([a, b], ensure_ascii=False)
    todo = {(a, b) for a, b in pairs if key(a, b) not in store}
    print(f"{len(pairs)} pairs, {len(todo)} new")
    if todo:
        store |= {key(a, b): round(v, 5) for (a, b), v in compute(todo).items()}
        part = path.with_suffix(".part")
        part.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
        part.replace(path)
    return {(a, b): store[key(a, b)] for a, b in pairs}


if __name__ == "__main__":
    main()
