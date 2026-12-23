"""Backbone latency per view on the GPU (batch 1 and 64, half precision) and head latency; medians over repeated runs."""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features import load_backbone
from fair_compare import OURS

dev = torch.device("cuda"); out = {}


@torch.inference_mode()
def ms(f, n):
    for _ in range(10): f()
    t = []
    for _ in range(n):
        torch.cuda.synchronize(); a = time.perf_counter(); f(); torch.cuda.synchronize(); t.append((time.perf_counter() - a) * 1e3)
    return sorted(t)[len(t) // 2]


for name, hi in (("dinov2_vits14", 308), ("vit_base_patch16_clip_224.openai", 304)):
    m = load_backbone(name).to(dev).half(); D = 384 if "vits" in name else 768; r = {}
    for bs, n in ((1, 100), (64, 20)):
        for res in (224, hi):
            x = torch.randn(bs, 3, res, res, device=dev).half(); r[f"{res}px_bs{bs}_ms"] = round(ms(lambda: m.forward_features(x), n), 3)
        h = OURS(3, 64)(D, 100).to(dev).eval(); z = torch.randn(bs, 3, 20, D, device=dev); r[f"head_bs{bs}_ms"] = round(ms(lambda: h(z), n), 3)
        r[f"cost_ratio_bs{bs}"] = round(r[f"{hi}px_bs{bs}_ms"] / r[f"224px_bs{bs}_ms"], 3)
    out[name] = r; print(name, r, flush=True)
json.dump(out, open("results/verification/cost.json", "w"), indent=2)
