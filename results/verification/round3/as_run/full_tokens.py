"""Round 3 design data: ALL patch tokens (not 16 averages) for the training split only. Standard cropping. Files are temporary design data.
Per image: g224 (256 patches), c224 (256), g308 (484), each followed by the CLS tokens of the last four blocks. Half precision, one memory-mapped file per flip."""
import argparse, os, sys, time, numpy as np, torch
sys.path[:0] = ["benchmarks/verification", "data/logs"]; sys.argv, A = [sys.argv[0], "none"], sys.argv[1:]
import torchvision.transforms.v2.functional as TF
from torch.utils.data import DataLoader, Dataset
import extract_features as E
ap = argparse.ArgumentParser(); ap.add_argument("sets", nargs="+"); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--out", default="data/full"); a = ap.parse_args(A)
try: open("/proc/self/oom_score_adj", "w").write("1000")
except OSError: pass
class Std(Dataset):
    def __init__(s, b): s.b = b
    def __len__(s): return len(s.b)
    def __getitem__(s, i):
        im, y = s.b[i]; im = im.convert("RGB"); w, h = im.size; q = min(w, h) * 224 / 256
        cut = lambda f, o: TF.pil_to_tensor(im.resize((o, o), 3, box=((w - q * f) / 2, (h - q * f) / 2, (w + q * f) / 2, (h + q * f) / 2))); return cut(1, 224), cut(.72, 224), cut(1, 308), y
D = "dinov2_vits14"; m = E.load_backbone(D).cuda(); mean, std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in E.NORMS["imagenet"]); os.makedirs(a.out, exist_ok=True); T = 256 + 4 + 256 + 4 + 484 + 4
for ds in a.sets:
    base = E.load_split(ds, "train", "data"); N = len(base); need = 2 * N * T * 384 * 2 / 1e9; st = os.statvfs(a.out)
    if st.f_bavail * st.f_frsize / 1e9 - need < 60: raise SystemExit(f"{ds}: would leave less than 60 GB free")
    t0 = time.time(); mm = {f: np.lib.format.open_memmap(f"{a.out}/{ds}__train{f}.npy.tmp", "w+", np.float16, (N, T, 384)) for f in ("", "f")}; Y = []; n = 0
    with torch.inference_mode():
        for *v, y in DataLoader(Std(base), 64, num_workers=a.workers, pin_memory=True):
            for f in ("", "f"):
                out = []
                for x in v:
                    z = (x.cuda(non_blocking=True).float() / 255 - mean) / std; z = z.flip(-1) if f else z
                    with torch.autocast("cuda", dtype=torch.float16): c, p, c4 = E.encode(m, z)
                    out += [p.half(), c4.half()]
                t = torch.cat(out, 1); assert t.shape[1:] == (T, 384), t.shape; mm[f][n:n + len(y)] = t.cpu().numpy()
            n += len(y); Y.append(y.numpy())
    for f, q in mm.items(): q.flush(); os.replace(f"{a.out}/{ds}__train{f}.npy.tmp", f"{a.out}/{ds}__train{f}.npy")
    np.save(f"{a.out}/{ds}__labels.npy", np.concatenate(Y)); print(ds, N, f"{need:.1f} GB {time.time() - t0:.0f}s", flush=True)
