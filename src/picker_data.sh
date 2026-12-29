#!/bin/bash
# Candidates for the answer picker: unseen training rows (to learn) and dev (to test). Resumes.
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 PYTHONWARNINGS=ignore
for job in "$@"; do  # split:view
  ok=1
  for i in 1 2 3; do
    .venv/Scripts/python src/candidates.py --adapter lora_4b_r1 --split "${job%%:*}" --view "${job##*:}" >> outputs/picker_data.log 2>&1 && { ok=0; break; }
    sleep 60
  done
  [ $ok = 0 ] && echo "$(date +%T) $job done" || { echo "$job failed"; exit 1; }
done
