# Paper plan: FENRIX at SemEval-2027 Task 6

Working title: "FENRIX at SemEval-2027 Task 6: Agreeing on What Was Heard and What Was Seen"

Authors, in this order (given by Fahim, 30 Dec 2026): Fahim Foysal, Shefa Tabasum, Sadman Sakib.
Still needed: affiliation and email for each, corresponding author.

The part of the title after the colon described the "heard and seen" idea. The full test (31 Dec) shows no clear gain, so change it once the main idea is chosen.

Venue: SemEval-2027 workshop, co-located with ACL 2027, Kyoto, Japan (ACL dates 17-22 Aug 2027).
Tentative: submit Feb 2027, notification Mar, camera-ready Apr. Submission link not found yet. Not anonymous.
Page limit: Task 6 notes say 4, the general SemEval page says 5. Use 4 until the organisers confirm.

## Pipeline

1. **Hear.** Open speech model keeps 5 transcripts per question, not one. Question repair restores misheard question words.
2. **Look.** The image is read at several sizes by one small fine-tuned model (Qwen3.5-4B + LoRA, 8 GB laptop GPU).
3. **Agree.** Every transcript x image-size pair gives scored answers. The final answer is the one that the task's own
   metric expects to score best over all pairs.
4. **Pick.** A small trained model replaces the plain agreement rule. It learns only from training rows that the
   main model never saw, so it learns from real mistakes.

## What we can claim as new, and what we cannot

| Part | Status | Closest work found (29 Dec 2026, search summaries only, papers not read in full) |
|---|---|---|
| Joint agreement over transcripts AND image sizes, using the task metric | **No clear gain in the full test (31 Dec)**: 0.8590 to 0.8611, +0.0021, 95% CI -0.0003 to +0.0047. Report as an analysis, not as the main claim | Cascaded vs end-to-end spoken VQA: arXiv 1705.00464, 2505.23308 |
| Picker trained on rows held out from fine-tuning, on top of that | Tested 30 Dec: no gain (rule 0.8517, picker 0.8499, change -0.0018, 95% CI -0.0062 to +0.0026). Not a claim for now | HLTCOE at TREC 2025, reranks generated answers for video QA: arXiv 2512.07738 |
| Question-word repair for spoken Bangla | Supporting claim. +0.0082 F1 on dev | none found |
| Is cultural VQA really cultural? Score with no image at all (0.5955) and by answer type | Analysis claim | BLEnD-Vis has a text-only baseline: arXiv 2510.11178; MMA-ASIA checks grounding: 2510.08608 |
| Several image views at test time | **Not new** | TTAug, ICLR 2026: arXiv 2510.03574 |
| Agreement under BERTScore (minimum Bayes risk) | **Not new** | Suzgun et al., crowd sampling: arXiv 2211.07634 |
| Fine-tuning with random image sizes (run r2) | Not new; an ingredient | |

TTAug reports that combining views token by token beats combining whole answers. We should compare with it.

## Experiments the paper needs

- [x] r1 vs r2, same dev set: +0.0137 with agreement (0.8517 to 0.8654)
- [x] agreement rule vs picker (no gain), all 884 dev questions, with confidence intervals
- [x] 1 vs 5 transcripts, and transcripts x views (no clear gain, so only an analysis)
- [ ] token-level combination of views as a baseline
- [ ] question repair on/off (done), written vs spoken (done), no image (done)
- [ ] error analysis on about 100 answers, by hand, with a Bangla speaker
- [ ] metric check: how many points does a wrong but fluent answer get?

## Next training idea

Tune the model directly on its own candidate lists, weighted by the task metric (minimum risk training; known in
translation, arXiv 2307.03131; no VQA match found in one search). Only after r2 has been measured.

### Tested 1-2 Jan 2027, no gain: train the way we answer

0.8654 (r2) to 0.8615; the control with the usual loss got 0.8608. Not a claim. The paper still needs a main idea.

At test time we pool answers from several image sizes and let the task metric choose. Train for exactly that: build the
same pooled answer list for training questions and raise the expected task score of the pool, not of one view alone.

Not new by itself: training on a metric. Medical VQA already uses BERTScore-type rewards with reinforcement learning, and
arXiv 2508.12957 reports "reward collapse" (wrong answers score almost as high as right ones). View-consistent rewards
also exist (SVQA-R1, arXiv 2506.01371). What we did not find in five searches (summaries only, 1 Jan): training on the
pooled answer list over image sizes with the same rule used at test time. Read both papers in full before claiming it.

Needed comparisons: r2 alone; score training on one view; score training on the pool. Each with and without agreement.

## Rules to respect

Public weights only on evaluation inputs. Dev is never trained on until all choices are fixed. Max 4 pages, cite OASIS (arXiv 2510.06371).
