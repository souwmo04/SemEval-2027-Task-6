"""How well the speech model heard the questions (dev only): word and character error rate.

    python src/hearing.py
"""
import re
import sys
import unicodedata

from common import DIGITS, load_rows, load_spoken


def distance(a, b) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def plain(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(DIGITS).lower()
    return re.sub(r"[^\w\u0980-\u09ff]+", " ", text).strip()


sys.stdout.reconfigure(encoding="utf-8")
said = {r["id"]: r["question"] for r in load_rows("dev")}
we = wn = ce = cn = exact = 0
worst = []
rows = load_spoken("dev")
for r in rows:
    a, b = plain(said[r["id"]]), plain(r["question"])
    w, c = distance(a.split(), b.split()), distance(a, b)
    we, wn, ce, cn, exact = we + w, wn + len(a.split()), ce + c, cn + len(a), exact + (a == b)
    worst.append((c / max(1, len(a)), said[r["id"]], r["question"]))
print(f"{len(rows)} clips: WER {we / wn:.3f}, CER {ce / cn:.3f}, word-perfect {exact / len(rows):.3f}")
for c, a, b in sorted(worst, reverse=True)[:6]:
    print(f"{c:.2f}\n  said  {a}\n  heard {b}")
