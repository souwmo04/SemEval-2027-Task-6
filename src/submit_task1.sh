#!/bin/bash
# Bangla Task 1 (spoken) submission file; needs listen.py to have run for the split. Uploads nothing.
#   bash src/submit_task1.sh devtest
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 PYTHONWARNINGS=ignore
SPLIT=${1:-devtest}; PY=.venv/Scripts/python; DIR=outputs/submit_${SPLIT}_bn_task1; mkdir -p "$DIR"
view() {  # resumes, up to 3 attempts
  for i in 1 2 3; do $PY src/candidates.py --spoken --adapter lora_4b_r1 --split "$SPLIT" --view "$1" >> "outputs/cand_spoken_$SPLIT.log" 2>&1 && return 0; sleep 60; done
  return 1
}
pack() {  # settings chosen on dev, see RESULTS.md
  $PY src/agree.py --spoken --split "$SPLIT" --views $1 --name "$2" --fixed "$3" > "outputs/$2.log" 2>&1 || return 1
  $PY official/format_checker/check_format.py --pred "outputs/${SPLIT}_$2.jsonl" --lang bn --ids "data/rows/${SPLIT}_bn.jsonl" || return 1
  cp "outputs/${SPLIT}_$2.jsonl" "$DIR/prediction.jsonl"
}
view full768 || { echo "view full768 failed"; exit 1; }
pack "full768" task1_submit1 '{"views":["full768"],"temp":4.0,"mbr":true}' || { echo "packing failed"; exit 1; }
echo "$(date +%T) first file ready"
view full1152 || { echo "view full1152 failed; one-view file kept"; exit 1; }
pack "full768 full1152" task1_submit2 '{"views":["full768","full1152"],"temp":2.0,"mbr":true}' || { echo "packing failed"; exit 1; }
echo "$(date +%T) two-view file ready"
