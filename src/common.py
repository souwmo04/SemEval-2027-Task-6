"""Shared paths, data loading and answer typing for the FENRIX system."""
from __future__ import annotations

import io
import json
import re
import subprocess
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "data" / "rows"
OUT = ROOT / "outputs"

# Models already on this laptop. They are read in place and never copied.
HF_CACHE = Path("D:/langcode model/hub")
MODELS = {
    "0.8b": "Qwen/Qwen3.5-0.8B",
    "2b": "Qwen/Qwen3.5-2B",
    "4b": "Qwen/Qwen3.5-4B",
}

DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
COLOURS = ("লাল|নীল|সবুজ|হলুদ|সাদা|কালো|গোলাপি|গোলাপী|কমলা|বেগুনি|বেগুনী|বাদামি|বাদামী|ধূসর|"
           "সোনালি|সোনালী|রুপালি|রুপালী|রূপালি|রূপালী|আকাশি|আকাশী|খয়েরি|খয়েরী|মেরুন")


def load_rows(split: str, lang: str = "bn") -> list[dict]:
    with (ROWS / f"{split}_{lang}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


WORD = r"(?<![\u0980-\u09FF]){}(?![\u0980-\u09FF])"
ASKS = re.compile(WORD.format(r"(?:কোন|কোন্|কোনটি\S*|কোনটা\S*|কোনগুলো\S*|কী\S*|কি|কত\S*|কয়\S*|কয়\S*|কে|কারা?|কাদের|কাকে|"
                              r"কোথা\S*|কখন|কেন|কেমন|কবে|কিসের?|কীসের?)"))


def repair_question(text: str) -> str:
    """Undo two spelling-level mishearings that change what is asked. Uses facts of the training questions only.

    "কোন" (which) is often heard as "কোনো/কোনও" (any), which turns the question into a yes/no one.
    Training questions always ask something, so a transcript without a question word gets it back.
    "কি" and "কী" sound the same, and training questions write "কী" (1954 against 3).
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub(WORD.format("কি"), "কী", text)
    if not ASKS.search(text):
        text = re.sub(WORD.format("কোন(?:ো|ও)"), "কোন", text, count=1)
    return text


def load_spoken(split: str, repair: bool = True) -> list[dict]:
    """Task 1 rows: `question` is what the speech model heard, never the written question."""
    with (OUT / f"asr_{split}_bn.jsonl").open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [{**r, "question": repair_question(r["question"])} for r in rows] if repair else rows


def heard_versions(row: dict) -> list[tuple[str, float]]:
    """Different transcripts of one clip after repair, best first, each with its speech score (mean log-probability).

    Transcripts that become equal after repair are merged and keep the better score.
    """
    best: dict[str, float] = {}
    for text, score in row["heard"]:
        text = repair_question(text)
        best[text] = max(score, best.get(text, -1e9))
    return sorted(best.items(), key=lambda x: -x[1])


def model_path(name: str) -> Path:
    """Local snapshot folder of a cached model; fails instead of downloading."""
    repo = MODELS[name]
    snaps = HF_CACHE / f"models--{repo.replace('/', '--')}" / "snapshots"
    for snap in sorted(snaps.glob("*")):
        if (snap / "config.json").exists() and list(snap.glob("*.safetensors")):
            return snap
    raise FileNotFoundError(f"no complete local copy of {repo} under {snaps}")


class ImageStore:
    """Reads images straight from the zip, so they are never unpacked to disk."""

    def __init__(self, split: str):
        self.zip = zipfile.ZipFile(ROOT / "data" / f"{split}_images.zip")
        self.names = {Path(n).name: n for n in self.zip.namelist() if n.endswith(".jpg")}

    def has(self, row: dict) -> bool:
        return Path(row["image"]).name in self.names

    def open(self, row: dict):
        from PIL import Image
        data = self.zip.read(self.names[Path(row["image"]).name])
        return Image.open(io.BytesIO(data)).convert("RGB")


def normalise(text: str) -> str:
    """Loose form used only for our own exact-match diagnostics."""
    text = unicodedata.normalize("NFC", text).translate(DIGITS).lower()
    return re.sub(r"[\s।.,;:!?'\"“”‘’()\-]+", " ", text).strip()


def answer_type(answer: str) -> str:
    """Type read from a gold answer. For training the router and for analysis only."""
    a = normalise(answer)
    if re.fullmatch(r"\d+( ?(টি|টা|জন|খানা))?", a):
        return "count"
    if re.search(COLOURS, unicodedata.normalize("NFC", answer)):
        return "colour"
    if re.search("ডান|বাম|বাঁ দিক|বাঁদিক|উপরে|ওপরে|নিচে|সামনে|পেছনে|পিছনে|মাঝখানে", answer):
        return "position"
    if re.search(r"[A-Za-z]|\d{2,}", a):
        return "text"
    return "object"


def free_gpu_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True, timeout=15).stdout
    return int(out.split()[0])
