"""Run the unmodified official scorer with the local copy of its pinned encoder.

    python src/score.py outputs/<predictions>.jsonl            # CPU, GPU left free
    python src/score.py outputs/<predictions>.jsonl --gpu

The checkpoint ships as pytorch_model.bin, which transformers refuses to load on
torch < 2.6. The first run therefore writes the same tensors as safetensors.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from common import ROOT, ROWS

ENCODER = Path.home() / ".cache" / "mmcqa" / "mmbert"


def convert() -> None:
    target = ENCODER / "model.safetensors"
    if target.exists():
        return
    import torch
    from safetensors.torch import load_file, save_file
    state = torch.load(ENCODER / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
    state = {k: v.clone().contiguous() for k, v in state.items()}
    part = ENCODER / "model.safetensors.part"
    save_file(state, str(part), metadata={"format": "pt"})
    check = load_file(str(part))
    if check.keys() != state.keys() or not all(torch.equal(check[k], state[k]) for k in state):
        raise RuntimeError("converted weights differ from the original")
    del check
    part.replace(target)
    print(f"converted {len(state)} tensors, verified identical")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pred", type=Path)
    ap.add_argument("--gold", type=Path, default=ROWS / "dev_bn.jsonl")
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    convert()
    env = dict(os.environ, MMCQA_MODEL_DIR=str(ENCODER), HF_HUB_OFFLINE="1", PYTHONUTF8="1",
               MMCQA_THREADS="4")
    if not args.gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    out = args.pred.with_suffix(".scores.json")
    raise SystemExit(subprocess.call(
        [sys.executable, str(ROOT / "official" / "scorer" / "score.py"), "--gold", str(args.gold),
         "--pred", str(args.pred), "--out", str(out)], env=env))


if __name__ == "__main__":
    main()
