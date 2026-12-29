"""Task 1, step 1: turn the spoken Bangla questions into text.

    python src/listen.py --split dev --limit 32
    python src/listen.py --split devtest

Reads the audio straight from data/{split}_audio_bn.zip. Several transcripts per clip
are kept (beam search) with their log-probabilities. Rows are written in the Task 2
row format, so the image step can read them. Resumes if stopped.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import wave
import zipfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from common import OUT, ROOT, free_gpu_mib, load_rows

ASR = ROOT / "models" / "bangla-asr-whisper-medium"


class AudioStore:
    def __init__(self, split: str):
        self.zip = zipfile.ZipFile(ROOT / "data" / f"{split}_audio_bn.zip")
        self.names = {Path(n).stem: n for n in self.zip.namelist() if n.endswith(".wav")}

    def open(self, rid: str):
        """16 kHz mono float samples."""
        import numpy as np
        import torch
        import torchaudio.functional as AF
        with wave.open(io.BytesIO(self.zip.read(self.names[rid]))) as w:
            if w.getsampwidth() != 2:
                raise ValueError(f"{rid}: expected 16-bit audio")
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            x = x.reshape(-1, w.getnchannels()).mean(1) / 32768.0
            rate = w.getframerate()
        return AF.resample(torch.from_numpy(x).float(), rate, 16000).numpy()


def as_question(text: str) -> str:
    """Every clip is a question, but the speech model writes a full stop or nothing at the end."""
    return text.strip().rstrip("।.?! ") + "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=2)  # 8 x 5 beams overflows 8 GB
    ap.add_argument("--beams", type=int, default=5)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if free_gpu_mib() < 4000:
        sys.exit(f"GPU is busy: {free_gpu_mib()} MiB free. Nothing started.")

    audio = AudioStore(args.split)
    # The spoken question must come from the audio alone: only ids and images are taken from the rows.
    rows = [{"id": r["id"], "image": r["image"]} for r in load_rows(args.split)][:args.limit]
    out = OUT / f"asr_{args.split}_bn.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    missing = [r["id"] for r in todo if r["id"] not in audio.names]
    if missing:
        sys.exit(f"{len(missing)} clips missing, e.g. {missing[0]}")
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return

    import torch
    from transformers import GenerationMixin, WhisperForConditionalGeneration, WhisperProcessor
    processor = WhisperProcessor.from_pretrained(str(ASR))
    model = WhisperForConditionalGeneration.from_pretrained(str(ASR), dtype=torch.float16).to("cuda").eval()
    prompt = processor.tokenizer.convert_tokens_to_ids(
        ["<|startoftranscript|>", "<|bn|>", "<|transcribe|>", "<|notimestamps|>"])
    start = time.time()
    with out.open("a", encoding="utf-8") as fh, torch.inference_mode():
        for i in range(0, len(todo), args.batch):
            part = todo[i:i + args.batch]
            clips = [audio.open(r["id"]) for r in part]
            feats = processor(clips, sampling_rate=16000, return_tensors="pt").input_features
            # Whisper's own generate() stalls when asked for several transcripts, so the standard
            # beam search is called directly. Its best transcript matched the normal route.
            gen = GenerationMixin.generate(
                model, input_features=feats.to("cuda", torch.float16),
                decoder_input_ids=torch.tensor([prompt] * len(part), device="cuda"),
                num_beams=args.beams, num_return_sequences=args.beams, max_new_tokens=400,
                return_dict_in_generate=True, output_scores=True)
            texts = [as_question(t) for t in processor.batch_decode(gen.sequences, skip_special_tokens=True)]
            scores = gen.sequences_scores.tolist()
            for k, row in enumerate(part):
                span = slice(k * args.beams, (k + 1) * args.beams)
                heard = [[t, round(s, 4)] for t, s in zip(texts[span], scores[span])]
                fh.write(json.dumps({**row, "question": heard[0][0], "heard": heard,
                                     "seconds": round(len(clips[k]) / 16000, 2)}, ensure_ascii=False) + "\n")
            fh.flush()
            n = i + len(part)
            if (i // args.batch) % 10 == 0 or n == len(todo):
                print(f"{n}/{len(todo)}  {(time.time() - start) / n:.2f}s per clip, "
                      f"peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
