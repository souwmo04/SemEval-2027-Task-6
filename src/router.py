"""Question router plus a question-only ("blind") baseline. CPU only.

The router predicts the answer type from the question text alone, so it can run
on test items. The blind baseline never sees the image: whatever it scores shows
how much of the task language priors can solve.

    python src/router.py            # train on train, report on dev, save router
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

from common import OUT, answer_type, load_rows, normalise


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    train, dev = load_rows("train"), load_rows("dev")
    overlap = {r["id"] for r in train} & {r["id"] for r in dev}
    print(f"train {len(train)}  dev {len(dev)}  shared ids {len(overlap)}")

    x, y = [r["question"] for r in train], [answer_type(r["answer"]) for r in train]
    router = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=60000,
                        sublinear_tf=True),
        LogisticRegression(max_iter=300, C=4.0, class_weight="balanced"))
    router.fit(x, y)
    gold = [answer_type(r["answer"]) for r in dev]
    pred = router.predict([r["question"] for r in dev])
    print(classification_report(gold, pred, digits=3, zero_division=0))
    joblib.dump(router, OUT / "router_bn.joblib")

    by_type = defaultdict(Counter)
    for r, t in zip(train, y):
        by_type[t][r["answer"].strip()] += 1
    common = {t: c.most_common(1)[0][0] for t, c in by_type.items()}
    print("most common answer per type:", common)
    with (OUT / "dev_blind.jsonl").open("w", encoding="utf-8") as fh:
        for r, t in zip(dev, pred):
            fh.write(json.dumps({"id": r["id"], "answer": common[t]}, ensure_ascii=False) + "\n")
    hit = sum(normalise(common[t]) == normalise(r["answer"]) for r, t in zip(dev, pred))
    print(f"blind baseline exact match: {hit / len(dev):.3f}")


if __name__ == "__main__":
    main()
