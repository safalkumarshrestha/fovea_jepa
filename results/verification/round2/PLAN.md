# Round 2 test plan (written before any result on the new datasets)

**Design data.** Cross-validation on the training sets of Aircraft, Pets (DINOv2-S and CLIP-B) and CIFAR-100. No test split is used to choose the design.
The test scores of these datasets were already known from round 1, so they are not used as evidence for the round-2 design.

**Confirmation data, never used before.** CUB-200-2011, Stanford Cars and Food-101 with DINOv2 ViT-S/14; CUB-200-2011 and Stanford Cars with CLIP ViT-B/16. Five pairs.

**Methods.** The locked round-2 design; the round-1 FoveaCascade; the original CompactFoveationCortex; the strongest round-1 baselines (transformers and
late ensembles on two and three views, our head on one 308px view, linear probe). If the design uses mirrored training images, every method gets them.
Every method has the same tuning grid on the same 10% validation split, then 5 seeds, then one test evaluation.

**Primary comparisons** (Holm-corrected over all of them, paired bootstrap over images):
1. Round-2 design against the original head, both with all their views.
2. Round-2 design against the original head at equal average backbone cost: the cost of the original head at its own validation-chosen exit.
3. Round-2 design against the strongest baseline, picked by test accuracy (which favours the baseline).

All results are reported, whichever way they go.

## Design selection rule (added 2026-12-23 20:53 UTC, before any CIFAR-100 result and before most CLIP results; no test score seen)
For each candidate that was run on all four search sets: average its cross-validated accuracy at costs 1.25, 1.5, 1.86, 2.5 and at full cost, then average over the four sets.
The highest average wins; if a candidate with fewer parameters is within 0.1 points, the smaller one is used.

## Locked
prefix+flip+lg.2, chosen by the rule above from the complete search. Locked 2026-12-23 21:31 UTC, before any confirmation run.

## Notes added after the runs
- The selection script was first started before the CIFAR-100 search had finished and named `prefix+flip` from three candidates. It was rerun on the complete search,
  still before any confirmation run, and gave the locked design above. The script now refuses incomplete results.
- On Food-101 the three-view transformer ran out of GPU memory while being scored. It was rerun with smaller scoring batches (200 images), which does not change the method.
  No other method was rerun.
- `analyse_round2.py` was written before any confirmation result and was not changed afterwards. `round2_assets.py` (tables, figure) was written later and only formats results.

## Corrections (2026-12-24, after all test scores were known)
A review of the code after publication found the following. The plan above is unchanged.
- **Transformers.** The transformer baselines did not receive the three intermediate-block CLS tokens that the other methods use, although the paper said "all tokens". They were rerun with all 20 tokens
  per view under the same protocol (`corrected/`). The new runs are better on some pairs and worse on others. The first runs are kept under the name "last-layer tokens", and the strongest baseline is
  picked from both.
- **Exit of the original head.** Exited images were answered with its auxiliary logits; the released code uses its one-view forward pass. It was rerun with the released behaviour (`corrected/`).
  Accuracy at the exit changes by at most 0.03 points.
- **Statistics.** The planned bootstrap resampled test images only and ignored the variation between training seeds. The corrected one includes it. The gain over the original head on CUB-200 with DINOv2
  is then no longer significant: three of five pairs, not four. The result of the planned analysis is kept in `analysis_as_planned.json`.
- **Resuming.** `confirm.py` and `fair_compare.py` now refuse to continue a result file made with other settings. The released files were checked and were not affected.
- **Images and probes.** All views were made by squashing the photograph to a square, and the one-view linear probe was not trained to convergence. See `../cropping/` for the check with standard
  cropping, which removes the advantage of FoveaCascade-S on CUB-200 and Pets.
