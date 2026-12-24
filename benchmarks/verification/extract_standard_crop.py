"""DINOv2 ViT-S/14 features with standard preprocessing (short side to 256, bicubic, centre crop 224), instead of squashing the photo to a square.
Views on the same square region: g224, c224 (central 0.72, native detail), g308. Same file layout as extract_features.py, so confirm.py and logistic_probe.py can read them with --features."""
import argparse, os, time
import numpy as np
import torch
import torchvision.transforms.v2.functional as TF
from torchvision.transforms import InterpolationMode as IM
from torch.utils.data import DataLoader, Dataset
import extract_features as E
ap = argparse.ArgumentParser(); ap.add_argument("sets", nargs="+"); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--out", default="data/standard"); a = ap.parse_args()
try: open("/proc/self/oom_score_adj", "w").write("1000")
except OSError: pass
class Std(Dataset):
    def __init__(s, b): s.b = b
    def __len__(s): return len(s.b)
    def __getitem__(s, i):
        im, y = s.b[i]; im = im.convert("RGB"); w, h = im.size; q = min(w, h) * 224 / 256; cut = lambda f, o: TF.pil_to_tensor(im.resize((o, o), 3, box=((w - q * f) / 2, (h - q * f) / 2, (w + q * f) / 2, (h + q * f) / 2)))
        return cut(1, 224), cut(.72, 224), cut(1, 308), y
D = "dinov2_vits14"; m = E.load_backbone(D).cuda(); mean, std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in E.NORMS["imagenet"])
os.makedirs(a.out, exist_ok=True)
for ds in a.sets:
    for sp in ("train", "test"):
        t0 = time.time(); S, Y = {}, []; flips = sp == "train"
        with torch.inference_mode():
            for g, c, h, y in DataLoader(Std(E.load_split(ds, sp, "data")), 64, num_workers=a.workers, pin_memory=True):
                Y.append(y.numpy())
                for n, x in (("g224", g), ("c224", c), ("g308", h)):
                    for f in ("", "f") if flips else ("",):
                        z = (x.cuda(non_blocking=True).float() / 255 - mean) / std; z = z.flip(-1) if f else z
                        with torch.autocast("cuda", dtype=torch.float16): k, p, c4 = E.encode(m, z)
                        S.setdefault(n + f, []).append(E.pool(k.float(), p.float()).half().cpu().numpy()); S.setdefault(n + f + "_cls4", []).append(c4.half().cpu().numpy())
        for n, v in S.items(): np.save(f"{a.out}/{ds}__{D}__imagenet__{sp}__{n}.npy", np.concatenate(v))
        np.save(f"{a.out}/{ds}__{D}__imagenet__{sp}__labels.npy", np.concatenate(Y)); print(ds, sp, len(np.concatenate(Y)), f"{time.time() - t0:.0f}s", flush=True)
