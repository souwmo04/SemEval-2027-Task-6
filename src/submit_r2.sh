#!/bin/bash
# Task 1 and Task 2 Bangla files with adapter r2: two image sizes, best transcript, agreement. Resumes. Uploads nothing.
#   bash src/submit_r2.sh [split]
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 PYTHONWARNINGS=ignore
SPLIT=${1:-devtest}; PY=.venv/Scripts/python; A=lora_4b_r2
for task in 2 1; do
  sp=""; [ $task = 1 ] && sp="--spoken"
  for v in full768 full1152; do
    ok=0
    for i in 1 2 3; do $PY src/candidates.py $sp --adapter $A --split "$SPLIT" --view $v >> "outputs/cand_${SPLIT}_r2.log" 2>&1 && { ok=1; break; }; sleep 60; done
    [ $ok = 1 ] || { echo "task $task $v failed"; exit 1; }
    echo "$(date +%T) task $task $v done"
  done
  name=task${task}_r2; DIR=outputs/submit_${SPLIT}_bn_${name}; mkdir -p "$DIR"
  $PY src/agree.py $sp --adapter $A --split "$SPLIT" --views full768 full1152 --name $name \
    --fixed '{"views":["full768","full1152"],"temp":2.0,"mbr":true}' > "outputs/$name.log" 2>&1 || { echo "agreement failed"; exit 1; }
  $PY official/format_checker/check_format.py --pred "outputs/${SPLIT}_$name.jsonl" --lang bn --ids "data/rows/${SPLIT}_bn.jsonl" || exit 1
  cp "outputs/${SPLIT}_$name.jsonl" "$DIR/prediction.jsonl"
  echo "$(date +%T) task $task file ready: $(wc -l < "$DIR/prediction.jsonl") answers"
done
