# Fovea-JEPA: Periphery-First Conditional Foveation with Online Cortical Mean Adaptation

Official PyTorch implementation, reproducible benchmarks, and manuscript source for:

> **Periphery-First Conditional Foveation with Online Cortical Mean Adaptation for Ultra-Compact Multi-Glimpse Vision Transformer Fusion**  
> **Safal Kumar Shrestha** — Independent Researcher, Kathmandu, Nepal

## Repository Structure

```text
fovea-jepa/
├── src/fovea_jepa/
│   ├── __init__.py                        # Public package exports
│   └── core.py                            # CompactFoveationCortex & FoveaJEPA architecture
├── tests/
│   └── test_fovea_jepa.py                 # 13 unit & integration tests (incl. TorchScript parity)
├── benchmarks/
│   └── run_gpu_benchmark.py               # Multi-dataset GPU benchmark runner
├── notebooks/
│   └── fovea_jepa_gpu_q1_colab.ipynb      # Self-contained Google Colab GPU notebook
├── results/
│   ├── gpu_q1_results.json                # Full-scale GPU benchmark logs (3 seeds)
│   ├── diagnostic_8baseline_results.json  # Controlled 8-baseline Tiny-ImageNet logs
│   ├── q1_mechanistic_upgrades.json       # DINOv2-B/14, internal val, early-exit & gate stats
│   └── paper_benchmark_table.csv          # Benchmark summary CSV
├── paper/
│   ├── fovea_jepa_q1_paper.pdf            # Compiled 7-page manuscript
│   ├── fovea_jepa_q1_paper.tex            # Standalone LaTeX source
│   └── figures/                           # All 5 publication figures
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Headline GPU Benchmark Results (3 Seeds, $224 \times 224$)

| Dataset | Frozen Backbone | $N_{\text{test}}$ | 1-View LP | 2-View Concat | Rank-16 Adapter (1V) | Ours (Full 2V) | Ours Cond. ($	heta_H=0.85$) | 2nd-View Skipped |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Oxford-IIIT Pets (37) | DINOv2-S/14 | 3,669 | 93.72 ± 0.19 | 93.24 ± 0.23 | 93.24 ± 0.32 | **94.66 ± 0.04** | **94.66 ± 0.04** | **72.0%** |
| Oxford-IIIT Pets (37) | OpenCLIP-B/16 | 3,669 | 91.08 ± 0.17 | 91.76 ± 0.17 | 91.47 ± 0.19 | **93.29 ± 0.10** | **93.29 ± 0.10** | **55.9%** |
| CIFAR-100 (100) | DINOv2-S/14 | 10,000 | 84.83 ± 0.13 | 84.10 ± 0.09 | 84.74 ± 0.09 | **87.05 ± 0.14** | **87.05 ± 0.16** | **64.0%** |
| Tiny-ImageNet-200 (200) | DINOv2-S/14 | 10,000 | 82.66 ± 0.03 | 81.32 ± 0.10 | 82.80 ± 0.11 | **84.60 ± 0.07** | **84.61 ± 0.08** | **61.9%** |

All gains over 1-View LP and 2-View Concat LP are statistically significant at $p < 0.0001$ under image-clustered paired bootstrap ($B = 10{,}000$).

## Installation & Quickstart

```bash
pip install -e ".[benchmarks,dev]"
python tests/test_fovea_jepa.py
```

### Minimal Usage

```python
import torch
from fovea_jepa import CompactFoveationCortex

# Frozen ViT tokens: [B, K=2 views, 1 CLS + 16 pooled patches, D=384]
tokens = torch.randn(8, 2, 17, 384)
cortex = CompactFoveationCortex(in_dim=384, attn_dim=16, res_dim=16, num_classes=20)

# Training forward pass (returns fused logits + auxiliary periphery/fovea logits)
cortex.train()
logits, l0, l1 = cortex(tokens, return_aux=True)
kd_loss = cortex.cross_glimpse_kd_loss(logits, l0, l1, temp=2.0)

# Entropy-gated conditional inference (skip Glimpse 1 when H(l0) <= 0.85)
cortex.eval()
with torch.no_grad():
    logits_1v = cortex(tokens[:, :1])
```

### Reproducing Benchmarks & Paper

- **Google Colab GPU:** Open `notebooks/fovea_jepa_gpu_q1_colab.ipynb` in Colab with a T4/L4/A100 GPU and run all cells.
- **Local GPU CLI:** `python benchmarks/run_gpu_benchmark.py --dataset oxford_pets --backbone dinov2_vits14`
- **Compile Manuscript:** `cd paper && pdflatex fovea_jepa_q1_paper.tex && pdflatex fovea_jepa_q1_paper.tex`

## Citation

```bibtex
@article{shrestha2026foveajepa,
  title   = {Periphery-First Conditional Foveation with Online Cortical Mean Adaptation for Ultra-Compact Multi-Glimpse Vision Transformer Fusion},
  author  = {Shrestha, Safal Kumar},
  year    = {2026}
}
```
