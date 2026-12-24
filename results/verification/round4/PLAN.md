# Round 4: a head whose later looks are told what to look for

Written 2026-12-24 14:27 UTC, before any score of the candidates below existed. The 21 planned comparisons of round 3 stay as published, for the head that was locked there, whatever this round finds.

## Why
In round 3 the locked head is better than the late ensemble after the first view but gains less from the other two, and it lost to the late ensemble on SUN397 with DINOv2. This was seen in the TEST scores of DTD, RESISC45 and
SUN397 (it was also visible in the held-out training images during tuning). Those three test sets therefore cannot give clean evidence for a new head, and their test scores for it, if reported at all, are secondary.

## Candidates (`ask.py`)
1. **Classifier**: shared by all views (as now), one per view ("separate"), or shared plus a rank-16 correction per view ("private").
2. **What a later view is asked**: nothing (as now); "mix", queries shifted by the expected class embedding of the answer so far; "verify", each of the five best classes so far sends its own attention query to the next view and
   only these five scores are corrected.
3. **Control "own"**: as "verify", but the candidates are taken from the answer that already contains the new view. If it does as well, asking the first look brings nothing by itself.
Seven new heads next to the current head and the strongest rival (late ensemble, 64 queries), 8 settings each (learning rates 1e-3, 2.5e-3, 5e-3, 1e-2; weight decays 0.03, 0.3).

## Data
Training images only of DTD, RESISC45, SUN397, CUB-200 and Aircraft with DINOv2; 80% to train, 20% to compare, split seed 200.

## Rule
- Value of a head: held-out accuracy averaged over average costs 1.25, 1.5, 1.86, 2.5 and all views, then over the five datasets. The highest value wins; within 0.1 points the head with fewer parameters (averaged over the datasets) is used.
- "mix" or "verify" is adopted only if it beats the same classifier without it by more than 0.1 points, and again on a second split (seed 201). Otherwise the paper reports it as tried and not helpful.
- If no candidate is above the late ensemble with all views on average, the paper says so.

## Tests
ImageNet-1k (held back until the head is fixed; no ImageNet score exists yet) and further datasets never tested in this project, named here before their first score. The comparisons are written down at the same point.

---

# Round 4b: every expert reads every view

Added 2026-12-24 16:07 UTC, before any score of the candidates below existed.

**Already seen when this was written:** the round 4 search on DTD and Aircraft (split 200, training images). There "verify" did not help (against the same classifier without it, all views: -0.41 +/- 0.60, -0.35 +/- 0.57 and -0.77 +/- 0.47 points),
and one shared classifier gave the better first view (+1.9 against separate classifiers) while separate classifiers were level or slightly better with all views. The round 4 search continues on the other three datasets as planned and is reported whatever it shows.

## Idea (`grid.py`)
In a late ensemble expert v reads only view v: three backbone passes, three opinions. Here each of the three experts also reads the other two views: the same three passes give nine opinions, each expert is trained on three times as many views, and the
first view is already judged by three experts. The opinions so far are averaged with learned weights. The late ensemble (only the own view counts) and one shared head (one expert) are special cases.

| Name | What it is |
|---|---|
| grid light | exactly the three probes of the strongest rival (late ensemble, 64 queries), plus 9 fusion weights and 3 temperatures; an expert's loss counts 1 on its own view and 0.3 on the others |
| grid light equal | the same with all views counting 1 (no specialisation) |
| grid full, grid full equal | the same with three experts of the current head |
| grid heads | one pooling shared by three classifiers of the current head |
| late x3 (control) | three late ensembles side by side: also nine opinions, three times the parameters, but no expert reads a second view |

## Rule
- Same training images, batches, split (200), five datasets, eight settings and value as round 4. All heads of rounds 4 and 4b, the current head and the late ensemble with 64 queries are ranked in one table; the highest value wins, within 0.1 points the smaller head.
- More candidates on the same held-out images mean more luck for the winner. It therefore replaces the current head only if on a second split (seed 201), again averaged over the five datasets, it is above the current head AND above the late ensemble by more than 0.1 points each. Otherwise the current head stays.
- Reading every view is credited only if "grid light" is above the late ensemble (same probes) by more than 0.1 points on both splits. "late x3" shows whether more opinions alone do the same; it is reported next to it.
- The test plan (ImageNet-1k and datasets never used in this project) is written after this choice and before the first test score.

---

# Round 4c: is the range of weight decays wide enough?

Added 2026-12-24 17:20 UTC, before any run with a weight decay above 0.3.

**Why:** in the tuning runs of round 3 that are finished (seven pairs, six heads each, training images only), 31 of 42 heads chose 0.3, the larger of the two weight decays on offer. The best value may lie outside the grid, for our head and for its rivals. The logistic probes had a wide range of
regularisation, so this could also explain why a logistic probe beat our head on SUN397.

**Check:** training images of SUN397, Aircraft and CUB-200 (split 200, same batches); the current head, the late ensemble with 64 queries, grid light and grid full, each with weight decays 0.3, 1 and 3 and the four learning rates of round 4.

**Rule:** if, for the current head or the late ensemble, the best setting above 0.3 is better than the best at 0.3 by more than 0.1 points (all views, mean of the three datasets), the new tests on datasets not used so far tune ALL heads with weight decays 0.3, 1 and 3. Otherwise the grid of round 3 is kept.
The results of round 3 are not repeated or replaced; the paper states that its grid had this limit. ImageNet keeps the published grid: with 1,281 images per class stronger regularisation matters less, and the grid is the same for all heads.
