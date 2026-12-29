# FENRIX at SemEval-2027 Task 6 (MMCultureQA)

Bangla visual question answering from an image and a written (Task 2) or spoken (Task 1) question, on one 8 GB laptop GPU.

**Authors:** Fahim Foysal, Shefa Tabasum, Sadman Sakib

## Pipeline

1. **Hear** (`src/listen.py`): a Bangla Whisper model transcribes the question; misheard question words are repaired.
2. **Look** (`src/train.py`, `src/candidates.py`): Qwen3.5-4B with a LoRA adapter proposes answers at several image sizes.
3. **Agree** (`src/agree.py`): the answer the task metric expects to score best over all candidates is chosen.

A trained picker (`src/picker.py`) was also tested and gave no gain. Work in progress; numbers are in [RESULTS.md](RESULTS.md).

## Setup

- Install `requirements.txt` into `.venv` (the scripts call `.venv/Scripts/python`, Windows with Git Bash).
- Get the data from the [task site](https://mmcultureqa-semeval27.github.io) and put it in `data/`; put the organisers'
  scorer and format checker in `official/`. Neither is included here, nor are model weights or answer files.
- Set `HF_CACHE` in `src/common.py` to your own model folder.

## Main commands

```bash
python src/train.py --model 4b --name r1 --epochs 1      # fine-tune
bash src/task1_dev.sh                                    # transcribe and score spoken dev questions
bash src/submit_bn.sh devtest                            # build and check a Task 2 file
bash src/submit_task1.sh devtest                         # build and check a Task 1 file
```
