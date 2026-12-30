#!/bin/bash
# Finish training run r2, score it on dev, then answer dev at two image sizes and combine. Resumes. Uploads nothing.
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 PYTHONWARNINGS=ignore; PY=.venv/Scripts/python; TOTAL=1494
step() { $PY -c "import torch;print(torch.load('outputs/lora_4b_r2/state.pt',map_location='cpu',weights_only=True)['step'])"; }
for i in 1 2 3; do
  [ "$(step)" -ge $TOTAL ] && break
  $PY src/train.py --model 4b --name r2 --init lora_4b_r1 --exclude unseen --sides 640 768 1024 \
    --epochs 1.6 --seed 21 --max-minutes 360 >> outputs/train_r2.log 2>&1 || sleep 60
done
S=$(step); echo "$(date +%T) training at step $S"; [ "$S" -ge $TOTAL ] || exit 1
P=outputs/dev_lora_4b_r2_768.jsonl
if [ ! -f "outputs/dev_r2_step${S}_768.jsonl" ]; then
  rm -f "$P"   # our own answers from an earlier checkpoint, kept as dev_r2_step*_768.jsonl
  $PY src/answer.py --model 4b --adapter lora_4b_r2 --max-side 768 >> outputs/eval_r2.log 2>&1 || exit 1
  cp "$P" "outputs/dev_r2_step${S}_768.jsonl"
fi
$PY src/score.py "$P" --gpu 2>/dev/null | grep -E "BERTScore|Coverage"; $PY src/show.py "$P" | head -6
for v in full768 full1152; do
  for i in 1 2 3; do $PY src/candidates.py --adapter lora_4b_r2 --view $v >> outputs/cand_r2.log 2>&1 && break; sleep 60; done
  echo "$(date +%T) $v: $(tail -1 outputs/cand_r2.log)"
done
$PY src/agree.py --adapter lora_4b_r2 --views full768 full1152 --name r2_agree \
  --fixed '{"views":["full768","full1152"],"temp":2.0,"mbr":true}' > outputs/agree_r2.log 2>&1 || exit 1
$PY src/score.py outputs/dev_r2_agree.jsonl --gpu 2>/dev/null | grep -E "BERTScore|Coverage"
echo "$(date +%T) done"
