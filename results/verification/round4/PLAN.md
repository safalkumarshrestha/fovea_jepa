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
