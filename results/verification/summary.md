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
