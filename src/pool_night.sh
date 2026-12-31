#!/bin/bash
# Wait for a free GPU, then: answer lists on unseen rows, pooled training, control training, dev scores. Resumes.
# Never stops other programs. Uploads nothing.   bash src/pool_night.sh [wait|lists|train|check]...
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 PYTHONWARNINGS=ignore; PY=.venv/Scripts/python
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d '\r '; }
wait_gpu() {   # free for $1 checks in a row, 30 s apart, so gaps between somebody else's jobs do not count
  local n=0; while [ $n -lt "$1" ]; do [ "$(free)" -ge 6800 ] && n=$((n+1)) || n=0; [ $n -lt "$1" ] && sleep 30; done; }
try() { local log=$1; shift; for i in 1 2 3 4; do "$@" >> "$log" 2>&1 && return 0; sleep 30; wait_gpu 10; done; echo "FAILED: $*"; return 1; }
for stage in "$@"; do
  case $stage in
    wait) wait_gpu 20;;
    lists) for v in full768 full1152; do try outputs/pool_lists.log $PY src/candidates.py --adapter lora_4b_r2 --split unseen --view $v || exit 1; done
           try outputs/pool_lists.log $PY src/pool_train.py --prepare || exit 1; grep "gold answer in" outputs/pool_lists.log | tail -1;;
    train) for m in pool ce; do try outputs/pool_train_$m.log $PY src/pool_train.py --loss $m --name $m || exit 1; tail -2 outputs/pool_train_$m.log; done;;
    check) for m in pool ce; do for v in full768 full1152; do try outputs/pool_dev.log $PY src/candidates.py --adapter lora_4b_$m --view $v || exit 1; done; done
           try outputs/pool_check.log $PY src/pool_check.py lora_4b_r2 lora_4b_pool lora_4b_ce || exit 1; tail -10 outputs/pool_check.log;;
  esac
  echo "$(date '+%d %b %T') finished: $stage"
done
