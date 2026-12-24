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
