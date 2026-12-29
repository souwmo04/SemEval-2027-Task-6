#!/bin/bash
# Overnight chain: picker data -> picker test -> training run r2 -> dev score. Every stage resumes. Uploads nothing.
#   bash src/night2.sh [training minutes]
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 PYTHONWARNINGS=ignore; PY=.venv/Scripts/python; MIN=${1:-540}
bash src/picker_data.sh unseen:full1152 dev:full1152 || echo "picker data incomplete; training goes on"
$PY src/picker.py --test dev > outputs/picker.log 2>&1 && echo "$(date +%T) picker tested" || echo "picker test failed, see outputs/picker.log"
END=$(( $(date +%s) + MIN * 60 ))
for i in 1 2 3 4; do  # restarts continue from the last checkpoint, within the same time budget
  left=$(( (END - $(date +%s)) / 60 )); [ $left -lt 10 ] && break
  $PY src/train.py --model 4b --name r2 --init lora_4b_r1 --exclude unseen --sides 640 768 1024 \
    --epochs 1.6 --seed 21 --max-minutes $left >> outputs/train_r2.log 2>&1 && { ok=1; break; }
  sleep 60
done
echo "$(date +%T) training: $(tail -1 outputs/train_r2.log)"
[ -f outputs/lora_4b_r2/adapter_model.safetensors ] || exit 1
STEP=$($PY -c "import torch;print(torch.load('outputs/lora_4b_r2/state.pt',map_location='cpu',weights_only=True)['step'])")
P=outputs/dev_lora_4b_r2_768.jsonl; rm -f "$P"   # our own output of an earlier checkpoint
$PY src/answer.py --model 4b --adapter lora_4b_r2 --max-side 768 >> outputs/eval_r2.log 2>&1 || exit 1
cp "$P" "outputs/dev_r2_step${STEP}_768.jsonl"
echo "step $STEP"; $PY src/score.py "$P" --gpu 2>/dev/null | grep -E "BERTScore|Coverage"; $PY src/show.py "$P" | head -6
echo "$(date +%T) done"
