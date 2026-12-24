# Round 3: design search and test plan

Everything in the design search uses training images only (CUB-200, Stanford Cars, FGVC-Aircraft, Oxford-IIIT Pets; DINOv2 ViT-S/14; standard resize and centre crop; two stratified 80/20 splits).
The test images of these four datasets were already used in earlier rounds, so they cannot give clean evidence for a new design. Clean evidence has to come from datasets not tested before.

## Selection rule (written 2026-12-24 07:54 UTC, after search A and before search B)
- Search A (14 heads) is finished. Its best head was "new m32": 32 attention queries over all patches, 90.66 mean accuracy with all views, against 89.92 for the best attentive probe and 87.12 for FoveaCascade-S.
- Search B repeats "new m32" next to variants of it and stronger rivals, with learning rates 1e-3 to 1e-2, because several heads chose the largest rate in search A.
- For every variant of the new head in search B: average the held-out accuracy at average costs 1.25, 1.5, 1.86, 2.5 and with all views, then average over the four datasets. The highest value wins.
  If a variant with fewer parameters is within 0.1 points, the smaller one is used.
- Settings are chosen per head and dataset by held-out accuracy, for our heads and for rivals alike.

## What search B has shown so far (written 2026-12-24 09:38 UTC; Cars still running)
A rival added in search B, one attentive probe per view with averaged logits ("late ensemble"), is about as good as our head with all views: ahead on CUB-200 (88.92 against at most 88.46),
level on Aircraft (86.92 against at most 87.38), behind on Pets (96.40 against at most 97.28). It can also stop early after any view, so it is tested with early exit like our head. It is the rival to beat.

## Test plan (written before any score on the new datasets existed)
**New datasets.** DTD (47 classes, official train / test of the parquet release), NWPU-RESISC45 (train and validation merged, test) and SUN397 (19,850 / 19,850 images). No image or score of these was used
before in this project. EuroSAT was downloaded but is left out: its photographs are 64 pixels wide, so crops and larger views add nothing. ImageNet-1k is tested on the official validation images, and the
ImageNet heads also on ImageNet-V2 (matched frequency), ImageNet-R and ImageNet-A without retraining. DINOv2 was pretrained on data that includes ImageNet-1k and images retrieved with DTD and SUN397.
**Backbones.** DINOv2 ViT-S/14 on every dataset, CLIP ViT-B/16 on DTD, RESISC45 and SUN397. That gives seven pairs: 3 x 2 and ImageNet.
**Used datasets.** CUB-200, Stanford Cars, Aircraft and Pets are reported as well, but as secondary evidence only: the design was searched on their training images and their test images were used in earlier rounds.

**Methods.** The locked new head; attentive probes on one 224px view, on one 308px view (without and with an MLP block) and on three views (without and with an MLP block); the late ensemble (with 32 and with 64 queries); FoveaCascade-S; the original
CompactFoveationCortex; logistic regression run to convergence on one and on three views (CLS and mean patch, which is close to multi-scale concatenation).
**Tuning.** Every trained head: 10 settings (learning rates 1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2; weight decays 0.03, 0.3), chosen on the same 20% of the training images; 30 epochs; then 5 seeds on all training images and one
pass over the test set. Exit thresholds come from the same held-out training images (largest threshold within 0.1 points of using all views). Logistic regression: 15 values of C on held-out training images.
ImageNet gets its own protocol (fewer epochs and seeds), written down here before its first validation score.

**Primary comparisons**, on each of the seven pairs, Holm-corrected over all 21 tests (paired bootstrap over test images plus the variation between seeds):
1. New head against FoveaCascade-S, all views.
2. New head against the strongest rival, all views. The rival is picked by test accuracy among all methods that are not ours, which favours the rival.
3. New head at an average cost of at most one 308px view (1.86) against the best rival that uses only one view. The exit threshold is moved until the average cost on the test images is not above that budget;
   this uses their entropies, not their labels.
**Secondary.** New head against the late ensemble at the same average cost; number of trained parameters; the ablations of search B (training images only).

**What will be claimed.** "Better" only where a primary test is significant after correction. If the new head does not beat the strongest rival, the paper says so. All pairs and all methods are reported.

Changed 2026-12-24 09:43 UTC, before any test score: the rate 2e-2 was added for every method, because the late ensemble chose the largest rate of search B on two of three datasets, and a late ensemble with 64
queries was added, because heads with 64 queries did well.

## A last idea, tried on training images only (2026-12-24, 09:50 to 10:16 UTC)
With all views the chosen head ties with the late ensemble in search B (91.00 against 91.01), so one more idea was checked before locking: placing the zoomed view where the first view's learned attention looks,
instead of at the centre (`aim_*.json`; 80/20 split, one split, probabilities of separately trained probes combined). Alone, the aimed view is better than the central one (88.52 against 87.27 on average).
Combined with the 224px and 308px views the difference is small (at best 91.20 against 90.95, the best of four placements), which is within noise. It was not adopted.

## Locked 2026-12-24 10:17 UTC, before any test score on the new datasets
**"new m32 last"**: 32 attention queries over all patches of each view (shared between views, with a learned shift per view), joined with the last-block CLS token and the mean patch, a low-rank residual, one cosine and linear
classifier shared by all views, logits fused after every view. It was chosen by the rule above on the complete search B: "new m64" had the highest value (90.800), and "new m32 last" is within 0.1 points (90.741) with
fewer parameters.
Expectation, stated in advance: a tie with the late ensemble in accuracy with all views.

Changed 2026-12-24 10:18 UTC, before any test score: RESISC45 and SUN397 are trained for 15 epochs instead of 30, for every method, to save time. That is still more steps (2,350 and 1,850 or more) than any dataset in the
design search (at most 1,500).

## ImageNet protocol (written 2026-12-24 13:31 UTC, before any ImageNet score, training or validation, existed)
Known at this time: the test scores of DTD and RESISC45 with both backbones. They do not change anything below; the head, the rivals, the grid and the comparisons are the ones fixed above.
- **Images.** All 1,281,167 training images. They are stored once as the central square, reduced to at most 352 pixels (bicubic, JPEG quality 92), which holds every view used here. The 50,000 validation images are the original
  files. Both get the same views as everywhere else. The extra compression of the training images is the same for every method.
- **Methods.** The ten heads of the other datasets, and two linear layers (CLS of one 224px view; CLS and mean patch of three views) trained in the same way. They take the place of the logistic regression, which would not fit in memory.
- **Tuning.** The same 10 settings for every method. 250 training images per class, two passes, batches of 1024 (488 steps); the setting and the exit threshold come from 20 other training images per class (20,000).
- **Final runs.** All training images, 10 epochs, batches of 1024 (12,510 steps, about the length DINOv2 uses for its linear probes), AdamW with 10% warm-up and cosine decay, three seeds with their own initialisation and batches.
- **Test.** One pass over the validation images after the last epoch. No score is computed on them before. The same runs then see ImageNet-V2 (matched frequency), ImageNet-R and ImageNet-A once, without retraining; for -R and -A
  only the 200 classes they contain can be answered. These three are secondary evidence.
- **Comparisons.** The three primary comparisons as defined above. This completes the 21 tests of the Holm correction.

Technical notes, no effect on scores: SUN397 with DINOv2 was stopped during tuning at 11:44 UTC and started again from the beginning at 13:21 UTC because its files lay on a slow disk; it had no scores.
Files are now read from 4 MB pieces with unchanged bytes (`pool.py`). ImageNet runs before the four secondary datasets.
The analysis of the 21 comparisons (`benchmarks/verification/analyse_round3.py`) was written at 12:30 UTC, when three of the seven pairs were known.
