# Fovea-JEPA and FoveaCascade

Small trained heads for frozen vision transformers that look at an image more than once.

> **FoveaCascade: Verifying and Improving Foveated Multi-View Heads on Frozen Vision Transformers**
> Safal Kumar Shrestha, Independent Researcher, Kathmandu, Nepal
> Paper: [`paper/fovea_cascade_paper.pdf`](paper/fovea_cascade_paper.pdf)

This paper re-tests the earlier manuscript (`paper/fovea_jepa_q1_paper.pdf`, method `CompactFoveationCortex`), corrects several of its claims, and introduces a stronger head, `FoveaCascade`.

## Results

Test accuracy (%), mean of 5 seeds. Every method had the same tuning budget on a validation split of the training set. The test set was not used for tuning.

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
- Its gain over the original `CompactFoveationCortex` is statistically significant (after correcting for multiple comparisons) on Aircraft and Tiny-ImageNet. On CIFAR-100 and Pets the lead is small and not proven.
- It is not proven to beat the tuned two-view transformer on Aircraft. No tested method was significantly better than `FoveaCascade`.
- Early exit skips the extra views for 42% to 100% of images with DINOv2 at almost no loss. With CLIP it costs 0.5 points.
- At the very low cost of the original head's own early exit, `FoveaCascade` is ahead on Aircraft and Pets (DINOv2), level on CIFAR-100, and behind on Tiny-ImageNet and Pets (CLIP).
- It is larger than the original head (402K against 108K trainable parameters on Pets), and uses up to three views.

### What changed from the earlier manuscript

- The reported accuracies of `CompactFoveationCortex` reproduce (within 0.3 points), and so do the exit rates on the original datasets.
- Much of the gain over a linear probe comes from the classifier head, not from the second view.
- "Naive two-view fusion degrades accuracy" does not hold once the baseline is tuned.
- A tuned two-view transformer beats `CompactFoveationCortex` on FGVC-Aircraft.
- The backbone called "OpenCLIP" is OpenAI CLIP ViT-B/16.
- `p < 0.0001` cannot be obtained from 10,000 bootstrap samples; the smallest two-sided value is 0.0002.
- The 20-class diagnostic suite, DINOv2-B/14 table, CPU latencies and ablations were not re-run, because their training code is not in this repository.

## Install and test

```bash
pip install -e ".[benchmarks,dev]"
python -m pytest tests
```

The TorchScript export test is skipped on PyTorch releases that no longer ship TorchScript.

## Use FoveaCascade

```python
import torch
from fovea_jepa import FoveaCascade

# Frozen ViT tokens per image: [N, 3 views, 20 tokens, D]. `encode_view` builds the 20 tokens of one view.
# Views: global 224px, central 0.72x crop at 224px, global 308px.
tokens, labels = torch.randn(64, 3, 20, 384), torch.randint(0, 20, (64,))

model = FoveaCascade(in_dim=384, num_classes=20)
model.fit_normalisation(tokens)          # statistics from training tokens only
model.loss(tokens, labels).backward()    # train with any optimiser

# Early exit: the two extra views are requested only for uncertain images
model.eval()
pred, exited = model.predict_cascade(tokens[:, 0], lambda idx: tokens[idx, 1:], threshold=0.5)
```

## Reproduce the paper

```bash
# run from the repository root; the first three scripts list their options with --help
python benchmarks/verification/extract_features.py --help   # cache frozen features
python benchmarks/verification/verify_claims.py --help      # original protocol, plus controls
python benchmarks/verification/fair_compare.py --help       # equal tuning for all methods, then one test evaluation
python benchmarks/verification/measure_cost.py              # backbone timings on your GPU (overwrites cost.json)
python benchmarks/verification/make_paper_assets.py         # every table, number and figure in the paper
cd paper && tectonic fovea_cascade_paper.tex                # needs XeTeX (Tectonic or xelatex)
```

## Layout

```text
src/fovea_jepa/core.py              CompactFoveationCortex and the FoveaJEPA model
src/fovea_jepa/cascade.py           FoveaCascade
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
