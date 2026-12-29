#!/bin/bash
# Task 1 (spoken questions): hear dev, score it end to end, then hear dev-test. Uploads nothing.
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 PYTHONWARNINGS=ignore; PY=.venv/Scripts/python; L=outputs/task1.log
try() { for i in 1 2 3; do "$@" >> $L 2>&1 && return 0; sleep 30; done; echo "FAILED: $*"; return 1; }
try $PY src/listen.py --split dev || exit 1
$PY src/hearing.py
try $PY src/answer.py --spoken --model 4b --adapter lora_4b_r1 --max-side 768 || exit 1
P=outputs/dev_spoken_lora_4b_r1_768.jsonl
$PY src/score.py $P --gpu 2>/dev/null | grep -E "BERTScore|Coverage"; $PY src/show.py $P
try $PY src/listen.py --split devtest || exit 1
echo "$(date +%T) done"
