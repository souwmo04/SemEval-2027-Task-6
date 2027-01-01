# FENRIX – SemEval-2027 Task 6 (MMCultureQA): results log

All numbers are on **Bangla dev, Task 2 (written questions), 884 items**. Dev is never used for training.
F1 comes from the unmodified official scorer (mmBERT, layer 17), run with torch 2.5.1 / transformers 5.5.1
rather than the leaderboard's 2.6.0 / 4.57.6, so small differences are possible.

| System | Image side | BERTScore F1 | Exact match* |
|---|---|---|---|
| Question only, no image (router + most common answer) | – | 0.5955 | 5.8% |
| Qwen3.5-4B, zero-shot, 4-bit | 1024 | 0.6974 | 13.7% |
| Qwen3.5-4B, zero-shot, 4-bit | 768 | 0.6908 | 13.1% |
| **Qwen3.5-4B + LoRA r1 (0.91 epoch)** | 768 | **0.8321** | **43.8%** |

\* Our own loose match (case, digits and punctuation normalised). Not an official metric.

## By answer type (768 px, exact match)

| Type | Zero-shot | LoRA r1 |
|---|---|---|
| colour | 35/119 | 69/119 |
| count | 6/87 | 44/87 |
| object | 63/540 | 229/540 |
| position | 5/62 | 20/62 |
| text | 7/76 | 25/76 |

Types are rule-based labels read from the gold answer, so they are approximate ("text" misses signs written
in Bangla, which fall under "object"). Counting is hurt by format ("দুটি" for "২") as well as by real miscounts.

## Router

Predicts the type from the question alone (character TF-IDF + logistic regression): 81.3% accuracy, macro F1 0.757.

## Fine-tuning setup (run r1)

8,230 training rows, 1 epoch, LoRA rank 16, learning rate 1e-4, batch 1 x 8 accumulation, 4-bit NF4 base,
768 px images, loss on answer tokens only. Peak GPU memory 4.5 GB, about 19 s per step.

r1 stopped at step 934 of 1,028 because of the time limit (about 22 s per step).

## Correction: stop token (29 Dec)

r1 first scored 0.8033. `answer.py` did not stop at `<|im_end|>`, so the model went on to invent another turn
and the script kept that text: 58 answers were "user" or empty and 15 more were wrong text. After the fix, r1
scores 0.8321. Same weights, same prompt. The faulty output is kept in `outputs/faulty_stop/`.
The zero-shot rows were made before the fix. They hold no "user" or empty answers, and re-running the first
60 (768 px) after the fix gave identical answers.

## Several views + agreement (first 350 dev questions only)

Beam search (5 candidates) per view, then a minimum-Bayes-risk choice under the official encoder. Settings were
picked by 2-fold cross-validation. F1 is from the same encoder and settings, not a separate official-scorer run.

| System, same 350 questions | F1 | Exact match |
|---|---|---|
| LoRA r1, greedy, 768 px | 0.8238 | 143 |
| LoRA r1, beam search, 768 px only | 0.8312 | - |
| LoRA r1, views + agreement | **0.8402** | 153 |
| Best candidate in the list (upper limit) | 0.9176 | - |

Gain over greedy +0.0164 (95% bootstrap +0.0065 to +0.0272); over beam search alone +0.0090 (+0.0017 to +0.0167).
The 1152 px view hit its time limit at 334 of 350. The region crop covers 45 questions and shows no clear extra gain.
Cost: about 3.5 s (768) + 4.6 s (1152) per question, against about 1 s for greedy.

## Dev-test file, Bangla Task 2 (built and submitted 29 Dec)

`outputs/submit_devtest_bn_task2/prediction.jsonl`, built by `src/submit_bn.sh`: LoRA r1, views 768 + 1152 px,
agreement with temperature 2.0, fixed from the 350 dev questions before any dev-test answer was made.
Official format checker: OK, 929 of 929 ids, no empty answers. The second view changed 258 of 929 answers.
The one-view version is `outputs/devtest_submit1.jsonl`. Official scores are below.

## Task 1, spoken questions, all 884 dev questions (29 Dec)

Speech model: OmiKhan/bangla-asr-whisper-medium, 5 beams, not fine-tuned by us. WER 0.101, CER 0.024, 29.1% of clips
word-perfect. The transcript then goes to LoRA r1 (greedy, 768 px). Official scorer:

| Question given to the image model | F1 | Exact match |
|---|---|---|
| Written (Task 2, for reference) | 0.8321 | 387 (43.8%) |
| Raw transcript | 0.8184 | 368 (41.6%) |
| Transcript + question repair | **0.8266** | 378 (42.8%) |

Question repair (`repair_question` in `src/common.py`): "কোন" (which) is often heard as "কোনো/কোনও" (any), which turns
the question into a yes/no one. 67 dev transcripts had it, 66 of them wrongly, and 16 answers were yes/no although no
training or dev gold answer is. Rule: if a transcript has no question word, the first "কোনো/কোনও" becomes "কোন"; also
"কি" becomes "কী". It repaired 65 dev questions, all 65 correctly, and wrongly changed none of the 8,230 training questions.
Gain +0.0082 (95% bootstrap +0.0041 to +0.0125). Remaining gap to written questions -0.0055 (-0.0101 to -0.0011).
Caveats: the error was noticed on dev, so the dev gain may be slightly optimistic. Dev audio is synthetic; the final
test uses human voices. Worst remaining errors: English names inside Bangla questions, and Arabic digits.
The unrepaired answers are kept in `outputs/dev_spoken_raw_768.jsonl`.

GPU memory note (29 Dec): the 1152 px view let PyTorch's cache grow to 15 GB on the 8 GB card, spilling into normal
RAM; the laptop hung during the Task 1 build and was restarted (likely cause, not proven). `candidates.py` now clears
the cache after each question: peak 8.6 GB on the 12 largest images, same candidates on 12 of 12.

## Dev-test file, Bangla Task 1 (built and submitted 29 Dec)

`outputs/submit_devtest_bn_task1/prediction.jsonl`, built by `src/submit_task1.sh`: repaired transcripts, LoRA r1, views
768 + 1152 px, agreement with the Task 2 settings (temperature 2.0; not re-tuned or measured on spoken dev questions).
Official format checker: OK, 929 of 929 ids, no empty answers. The second view changed 253 answers. 797 of 929 answers
equal the Task 2 file's (normalised). Three yes/no answers remain. Official scores are below.

## Official dev-test scores (submitted 29 Dec, about 9:35 PM, public)

| Bangla track | F1 | BLEU | Rank | 1st | 4th | 5th |
|---|---|---|---|---|---|---|
| Task 1, spoken | **0.8151** | 37.9 | 5 of 8 | 0.8988 | 0.8637 | us |
| Task 2, written | **0.8258** | 41.7 | 7 of 13 | 0.9154 | 0.8727 | 0.8427 |

Files: `outputs/submit_devtest_bn_task1/` and `..._task2/`. Both are below our dev estimates (one-view greedy on all dev:
0.8266 and 0.8321), so dev is a little optimistic for us. Gap to 5th in Task 2: 0.0169. The leaders are 0.05 to 0.09 ahead.

## Two views and the trained picker, all 884 dev questions (29 Dec, written questions)

| System | F1 | Exact match |
|---|---|---|
| Agreement rule, 768 + 1152 px | **0.8517** | 420 |
| Trained picker (extra trees, chosen by cross-validation on the held-out training rows) | 0.8499 | 410 |
| Best candidate in the list (upper limit) | 0.9205 | - |

Picker minus rule: -0.0018 (95% bootstrap -0.0062 to +0.0026). No gain, so the plain rule stays in use.

## Longer training, run r2 (30 Dec, all 884 dev questions, written, 768 px, greedy)

Starts from r1; mixed image sizes 640/768/1024; the 758 picker questions are left out. Time limit reached at step 1,205 of 1,494.

| Model | F1 | Exact match |
|---|---|---|
| LoRA r1 | 0.8321 | 387 (43.8%) |
| LoRA r2, step 1,205 | **0.8488** | 422 (47.7%) |

Gain +0.0167 (95% bootstrap +0.0082 to +0.0254). By type, r1 to r2: colour 69 to 71, count 44 to 47, object 229 to 255,
position 20 to 20, text 25 to 29. One image size only, so not comparable with the two-size 0.8517 of r1 above.

## Finished run r2 (30 Dec, step 1,494 of 1,494, all 884 dev questions, written)

| System | F1 | Exact match |
|---|---|---|
| r1, greedy, 768 px | 0.8321 | 387 |
| r1, 768 + 1152 px, agreement | 0.8517 | 420 |
| r2, greedy, 768 px | 0.8503 | 425 |
| **r2, 768 + 1152 px, agreement** (temperature 2.0, not re-tuned) | **0.8654** | 447 (50.6%) |

Longer training, 95% bootstrap: +0.0182 (+0.0097 to +0.0268) greedy, +0.0137 (+0.0059 to +0.0209) with agreement.
Agreement on top of r2: +0.0151 (+0.0100 to +0.0201). The last 289 steps added +0.0015, which could be chance (-0.0017 to +0.0048).
By type, r1 greedy to r2 agreement: colour 69 to 74, count 44 to 47, object 229 to 271, position 20 to 22, text 25 to 33.

Spoken dev clips: the best transcript equals the written question in 324 of 884; any of the up to 5 different ones does in 481.

## "Heard and seen": agreement over transcripts and image sizes (30 Dec, spoken dev questions, r2)

| System, all 884 spoken dev questions | F1 |
|---|---|
| Best transcript, 768 px, greedy | 0.8482 |
| **Best transcript, 768 + 1152 px, agreement** | **0.8590** |
| Up to 5 transcripts, 768 px, plus the best one at 1152 px (best setting of the grid) | 0.8577 |
| Written questions, same system (reference) | 0.8654 |

Cross-validation always chose the single best transcript, so the idea gives no gain here.
With 768 px only, 5 transcripts help slightly: 0.8499 to 0.8526, +0.0027 (+0.0002 to +0.0054; best of two settings tried).
Caveat: transcripts 2 to 5 were answered at 768 px only, so using them dilutes the stronger 1152 px view. A full test at both
sizes is still to do. The ceiling is low either way: written questions are only +0.0064 (+0.0024 to +0.0106) better than spoken ones.

## Official dev-test scores, second upload (31 Dec, about 3:07 AM, public)

r2, 768 + 1152 px, agreement. Files: `outputs/submit_devtest_bn_task1_r2/` and `..._task2_r2/`.

| Bangla track | First upload (r1) | Second upload (r2) | Rank | 1st | 3rd | Same system on dev |
|---|---|---|---|---|---|---|
| Task 1, spoken | 0.8151 | **0.8281** | 5 of 8 | 0.8988 | 0.8903 | 0.8590 |
| Task 2, written | 0.8258 | **0.8367** | 6 of 13 | 0.9154 | 0.8989 | 0.8654 |

Dev-test is about 0.03 below dev for both tasks, so dev overstates our level. The cause is not known yet.

## "Heard and seen", full test at both image sizes (31 Dec, spoken dev questions, r2)

| System, all 884 spoken dev questions | F1 |
|---|---|
| Best transcript, 768 + 1152 px, agreement | 0.8590 |
| Up to 5 transcripts, both sizes, 5-fold cross-validated | 0.8611 |
| Up to 5 transcripts, both sizes, best setting of the grid (chosen on dev, so optimistic) | 0.8616 |
| Best possible answer in the lists: best transcript / all transcripts | 0.9206 / 0.9289 |

Cross-validated change +0.0021 (95% bootstrap -0.0003 to +0.0047), 69 answers changed. The interval includes zero, so no
gain is shown. The setting was also unstable: half of the folds chose the single best transcript, half chose 5.
This replaces the first test above, where transcripts 2 to 5 had only one image size.

## Why is dev-test about 0.03 below dev? (31 Dec, not settled)

- Near-copies of training images are rare in both sets (dev 1.4%, dev-test 2.2%), so there is no sign that copies inflate dev.
- 62.4% of our dev answers also occur as training answers, 56.9% on dev-test; "object" questions 60.6% against 65.8%.
  This fits a somewhat harder, more open dev-test, but does not prove it.
- Lost points on dev by type: object 70%, text 9%, count 8%, colour 7%, position 6%.

## Training on the pooled answer, "train the way we answer" (1-2 Jan, written dev questions)

`src/pool_train.py`, started from r2, one pass over the 758 held-out training rows, 189 steps of 4, learning rate 5e-5.
Control "ce": same rows, steps and image sizes, usual loss. All 884 dev questions, agreement rule unchanged.

| System | 768 px, top of beam | Agreement, 768 + 1152 px | Change against r2, agreement (95% bootstrap) |
|---|---|---|---|
| **r2 (current)** | 0.8554 | **0.8654** (447 exact) | |
| pooled-answer training | 0.8497 | 0.8615 (433) | -0.0039 (-0.0103 to +0.0023) |
| usual loss on the same rows | 0.8540 | 0.8608 (428) | -0.0045 (-0.0111 to +0.0018) |

No gain. Against the control: +0.0007 (-0.0028 to +0.0042) with agreement, -0.0043 (-0.0080 to -0.0006) for the top answer.
Only one setting was tried (one pass, one learning rate, truncated gradient, 758 rows), so this shows that this run failed,
not that the idea cannot work. The single-view score training was not run. The control shows that 758 more rows do not help either.

Pooling the lists of several adapters with the same rule: r2 + r1 0.8650, r2 + ce 0.8667, r2 + pool 0.8649, all four 0.8684
(+0.0031, -0.0016 to +0.0076; best of five mixes tried, so not evidence of a gain). r2 stays the system.
