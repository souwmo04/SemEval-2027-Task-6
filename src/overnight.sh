#!/bin/bash
# One LoRA epoch of Qwen3.5-4B, then the fair before/after comparison on dev.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
run=lora_4b_r1
finished=0
for try in 1 2 3; do
  echo "$(date '+%F %T') training, attempt $try"
  if $PY src/train.py --model 4b --name r1 --epochs 1 --max-minutes 345 >> outputs/train_r1.log 2>&1; then
    finished=1; break
  fi
  echo "$(date '+%F %T') training stopped early:"; tail -n 3 outputs/train_r1.log | cut -c1-300
  sleep 30
done
[ $finished = 1 ] || { echo "training failed three times"; exit 1; }
tail -n 1 outputs/train_r1.log
status=0
evaluate() {  # $1 = prediction file, remaining arguments go to answer.py
  file=$1; shift
  echo "$(date '+%F %T') answering dev -> $file"
  $PY src/answer.py --model 4b --max-side 768 "$@" >> outputs/eval_r1.log 2>&1 || { echo "answering failed"; status=1; return; }
  $PY src/score.py "outputs/$file" --gpu 2>&1 | grep -A7 "^bn" || { echo "scoring failed"; status=1; }
  $PY src/show.py "outputs/$file"
}
evaluate dev_${run}_768.jsonl --adapter $run
evaluate dev_zeroshot_4b_768.jsonl
echo "$(date '+%F %T') finished, status $status"
exit $status
