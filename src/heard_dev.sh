#!/bin/bash
# Spoken dev: answers for each transcript (h1 = best) at each image size, for the "heard and seen" agreement. Resumes.
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 PYTHONWARNINGS=ignore
for job in full768:1 full1152:1 full768:2 full768:3 full768:4 full768:5 full1152:2 full1152:3 full1152:4 full1152:5; do
  ok=0
  for i in 1 2 3; do
    .venv/Scripts/python src/candidates.py --spoken --adapter lora_4b_r2 --view "${job%%:*}" --heard "${job##*:}" >> outputs/heard_dev.log 2>&1 && { ok=1; break; }
    sleep 60
  done
  [ $ok = 1 ] && echo "$(date +%T) $job done" || { echo "$job failed"; exit 1; }
done
