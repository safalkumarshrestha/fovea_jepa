# Fovea-JEPA and FoveaCascade

Small trained heads for frozen vision transformers that look at an image more than once.

> **FoveaCascade: Verifying and Improving Foveated Multi-View Heads on Frozen Vision Transformers**
> Safal Kumar Shrestha, Independent Researcher, Kathmandu, Nepal
> Paper: [`paper/fovea_cascade_paper.pdf`](paper/fovea_cascade_paper.pdf)

This paper re-tests the earlier manuscript (`paper/fovea_jepa_q1_paper.pdf`, method `CompactFoveationCortex`), corrects several of its claims, and introduces two stronger heads: `FoveaCascade`, and its improved version `FoveaCascade-S`, which was tested once on three unseen datasets.

> **Corrected on 2026-12-24.** A review of our own first version found mistakes, and some claims are now weaker. The main one: our images were squashed to a square, and our linear probe was undertrained. With standard cropping and a converged probe, **one cheap view with a linear probe matches `FoveaCascade-S` on CUB-200 and beats it on Pets**. Details are [below](#check-with-standard-cropping).

## Results

Test accuracy (%), mean of 5 seeds. Every method had the same tuning budget on a validation split of the training set. Test sets were not used for tuning.

### Check with standard cropping

Test accuracy (%), DINOv2 ViT-S/14, photographs resized and centre-cropped as usual. "Cost" is backbone compute relative to one 224px view. This check was made after the confirmation study, on test sets that were already used, and its comparisons are not corrected for multiple tests.

| Method | Cost | CUB-200 | Stanford Cars | Aircraft | Pets |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic probe, 224px view | 1 | 87.30 | 81.42 | 74.44 | **95.23** |
| Logistic probe, 224px view, mirrored images | 1 | **88.54** | 81.72 | 76.03 | **95.23** |
| Logistic probe, three views, mirrored images | 3.86 | 88.26 | 83.65 | 79.69 | 95.12 |
| Transformer 3-view | 3.86 | 87.63 | 84.06 | 81.22 | 94.49 |
| CompactFoveationCortex 2-view | 2 | 88.18 | 84.01 | 79.53 | 94.99 |
| Our head, 308px view | 1.86 | 87.98 | 85.02 | 80.60 | 95.05 |
| FoveaCascade | 3.86 | 88.30 | 85.71 | 80.85 | 94.69 |
| FoveaCascade-S | 3.86 | 88.49 | **86.00** | **81.90** | 94.71 |

- On CUB-200 and Pets, extra views and a larger head bring nothing over a converged linear probe on one view.
- On Stanford Cars and Aircraft, `FoveaCascade-S` is 2.4 and 2.2 points ahead of the best linear probe. On Aircraft it is not clearly ahead of the 3-view transformer.
- Probes that attend to every image patch are not compared yet.

**The two sections below use squashed images and weaker linear probes, so their gains over linear probes are too large.**

### Confirmation on unseen datasets

The design of `FoveaCascade-S` was fixed on training images of other datasets. The comparisons were written down before any score on these datasets existed ([`PLAN.md`](results/verification/round2/PLAN.md), which also lists later corrections). "Unseen" means unseen by our design process: DINOv2's own pretraining data was collected using the training images of these datasets, among others. All methods were trained with mirrored images.

| Method | CUB-200 (DINOv2-S) | Stanford Cars (DINOv2-S) | Food-101 (DINOv2-S) | CUB-200 (CLIP-B) | Stanford Cars (CLIP-B) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| LP 1-view | 85.27 | 79.62 | 88.95 | 76.82 | 85.50 |
| Late ensemble 2-view, multi-layer | 86.85 | 83.44 | 90.50 | 78.24 | 86.15 |
| Late ensemble 3-view, multi-layer | 87.57 | 84.47 | 91.05 | 78.57 | 86.90 |
| Transformer 2-view, last-layer tokens | 86.38 | 84.87 | 90.17 | 78.79 | 88.60 |
| Transformer 3-view, last-layer tokens | 86.72 | 86.02 | 91.10 | **80.54** | 89.23 |
| Transformer 2-view, all tokens | 86.28 | 85.33 | 90.42 | 79.65 | 87.97 |
| Transformer 3-view, all tokens | 86.76 | 85.47 | 91.10 | 79.56 | 88.79 |
| CompactFoveationCortex 2-view | 87.31 | 85.00 | 90.75 | 79.89 | 88.44 |
| Our head, 308px view | 87.68 | 85.67 | 91.54 | 76.87 | 86.65 |
| FoveaCascade | 87.61 | 86.45 | **91.72** | 79.94 | 89.06 |
| FoveaCascade-S | **87.73** | **87.05** | 91.71 | 80.38 | **89.62** |

- `FoveaCascade-S` beats the original `CompactFoveationCortex` significantly on three of five columns (both Cars columns and Food-101), with all views (+0.97 to +2.04 points) and at the same backbone cost. The gains on CUB-200 (+0.42 and +0.49) are not proven. On CUB-200 there is no advantage at that cost.
- **It does not beat every architecture.** Against the strongest baseline in each column, only Stanford Cars with DINOv2 is a significant win. On CUB-200 with CLIP a 3-view transformer has the higher mean, with about half the parameters. No rival was significantly better in the planned comparisons.
- Early exit loses at most 0.20 points and needs 1.7 to 2.1 units of backbone cost instead of 3.9.
- It has about three times the trainable parameters of the original head.

### First study

| Method | Aircraft (DINOv2-S) | CIFAR-100 (DINOv2-S) | Tiny-ImageNet (DINOv2-S) | Pets (DINOv2-S) | Pets (CLIP-B) | Flowers-102 (DINOv2-S) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LP 1-view | 72.82 | 85.22 | 83.30 | 93.64 | 91.80 | 99.37 |
| LP 1-view, multi-layer | 73.31 | 85.41 | 83.44 | 93.52 | 90.12 | 99.53 |
| Hybrid head 1-view | 72.97 | 85.24 | 83.36 | 94.30 | 91.30 | 99.55 |
| CompactFoveationCortex head, 1 view | 74.40 | 86.60 | 84.36 | 94.31 | 91.27 | 99.53 |
| LP 308px 1-view | 76.33 | 86.04 | 83.89 | 94.35 | 91.36 | 99.56 |
| LP 308px 1-view, multi-layer | 76.48 | 86.58 | 84.06 | 93.87 | 90.54 | 99.60 |
| Concat LP 2-view | 77.05 | 85.50 | 83.59 | 94.06 | 92.39 | 99.54 |
| Concat LP 2-view, multi-layer | 77.23 | 85.59 | 83.24 | 93.89 | 91.64 | 99.58 |
| Late ensemble 2-view | 76.65 | 85.67 | 83.77 | 94.31 | 92.20 | 99.59 |
| Late ensemble 2-view, multi-layer | 77.91 | 86.41 | 83.79 | 94.30 | 92.08 | **99.61** |
| Transformer 2-view | 80.38 | 86.16 | 83.38 | 94.18 | 92.94 | 99.33 |
| CompactFoveationCortex 2-view | 79.38 | 87.25 | 84.89 | 94.46 | 93.07 | 99.59 |
| Concat LP 3-view, multi-layer | 78.58 | 86.30 | 83.72 | 93.90 | 91.83 | 99.59 |
| Late ensemble 3-view, multi-layer | 78.18 | 87.27 | 84.60 | 94.27 | 89.66 | **99.61** |
| Transformer 3-view | 79.99 | 86.82 | 84.34 | 93.85 | 91.99 | 99.43 |
| Our head, 1 view | 75.19 | 86.60 | 84.25 | 93.99 | 91.84 | 99.54 |
| Our head, 308px view | 79.16 | 86.90 | 85.02 | 94.58 | 91.71 | **99.61** |
| Our head, 2 views | 80.95 | 87.37 | 84.75 | 94.06 | 91.65 | 99.60 |
| FoveaCascade (3 views) | **81.19** | **87.68** | **85.30** | **94.97** | **93.16** | 99.60 |

- `FoveaCascade` has the highest mean accuracy in five of six columns and ties on Flowers-102, where almost every method is near 99.6%.
- Its gain over the original head is statistically significant (after correcting for multiple comparisons) only on Aircraft. On Tiny-ImageNet, CIFAR-100 and Pets the lead is small and not proven.
- It is not proven to beat the tuned two-view transformer on Aircraft.
- Early exit skips the extra views for 42% to 100% of images with DINOv2 at almost no loss. With CLIP it costs 0.5 points.
- At the very low cost of the original head's own early exit, `FoveaCascade` is ahead on Aircraft and Pets (DINOv2), level on CIFAR-100, and behind on Tiny-ImageNet and Pets (CLIP).

### What changed from the earlier manuscript

- The reported accuracies of `CompactFoveationCortex` reproduce (within 0.3 points), and so do the exit rates on the original datasets.
- Much of the gain over a linear probe comes from the classifier head, not from the second view.
- "Naive two-view fusion degrades accuracy" does not hold once the baseline is tuned.
- `CompactFoveationCortex` does not beat a tuned two-view transformer on FGVC-Aircraft. The transformer has the higher mean, but the difference is not significant.
- The backbone called "OpenCLIP" is OpenAI CLIP ViT-B/16.
- `p < 0.0001` cannot be obtained from 10,000 bootstrap samples; the smallest two-sided value is 0.0002.
- The 20-class diagnostic suite, DINOv2-B/14 table, CPU latencies and ablations were not re-run, because their training code is not in this repository.

## Install and test

```bash
pip install -e ".[benchmarks,dev]"
python -m pytest tests
```

The TorchScript export test is skipped on PyTorch releases that no longer ship TorchScript.

## Use FoveaCascade-S

```python
import torch
from fovea_jepa import FoveaCascade

# Frozen ViT tokens per image: [N, 3 views, 20 tokens, D]. `encode_view` builds the 20 tokens of one view.
# Views: global 224px, central 0.72x crop at 224px, global 308px.
tokens, labels = torch.randn(64, 3, 20, 384), torch.randint(0, 20, (64,))

model = FoveaCascade.s_variant(in_dim=384, num_classes=20)
model.fit_normalisation(tokens)          # statistics from training tokens only
model.loss(tokens, labels).backward()    # train with any optimiser; see mirror_batch for the mirrored images

# Early exit: views are added one at a time, and only for images that are still uncertain
model.eval()
pred, views_used = model.predict_staged(tokens[:, 0], lambda idx, v: tokens[idx, v], threshold=0.5)
```

`FoveaCascade(in_dim, num_classes)` with `predict_cascade` is the first version, which goes from one view straight to all three. Choose the threshold on held-out training data.

## Reproduce the paper

```bash
# run from the repository root; scripts shown with --help list their options
python benchmarks/verification/extract_features.py --help   # cache frozen features
python benchmarks/verification/verify_claims.py --help      # original protocol, plus controls
python benchmarks/verification/fair_compare.py --help       # equal tuning for all methods, then one test evaluation
python benchmarks/verification/measure_cost.py              # backbone timings on your GPU (overwrites cost.json)
python benchmarks/verification/make_paper_assets.py         # tables, numbers and figures of the first study

# second study: design search on training data, then one confirmation run per dataset
python benchmarks/verification/improve.py --help
python benchmarks/verification/select_design.py             # applies the selection rule in PLAN.md
python benchmarks/verification/confirm.py --help
python benchmarks/verification/analyse_round2.py            # planned comparisons
python benchmarks/verification/round2_assets.py             # tables, numbers and figure of the second study

# check with standard cropping and converged linear probes
python benchmarks/verification/extract_standard_crop.py cub200 cars aircraft oxford_pets
python benchmarks/verification/confirm.py --help            # run with --features data/standard
python benchmarks/verification/logistic_probe.py --help     # run with --features data/standard
python benchmarks/verification/cropping_assets.py           # tables and numbers of this check
cd paper && tectonic fovea_cascade_paper.tex                # needs XeTeX (Tectonic or xelatex)
```

## Layout

```text
src/fovea_jepa/core.py              CompactFoveationCortex and the FoveaJEPA model
src/fovea_jepa/cascade.py           FoveaCascade and FoveaCascade-S
tests/                              unit tests for both
benchmarks/run_gpu_benchmark.py     original benchmark (probe and CompactFoveationCortex)
benchmarks/verification/            scripts behind the new paper
results/verification/               raw results behind the new paper (JSON, per-image correctness)
results/*.json, *.csv               logs of the earlier manuscript
paper/                              both papers, tables and figures
notebooks/                          original Colab notebook
```

## Citation

```bibtex
@article{shrestha2026foveacascade,
  title  = {FoveaCascade: Verifying and Improving Foveated Multi-View Heads on Frozen Vision Transformers},
  author = {Shrestha, Safal Kumar},
  year   = {2026}
}
```
