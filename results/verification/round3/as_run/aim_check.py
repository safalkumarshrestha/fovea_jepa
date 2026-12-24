"""Feasibility check, TRAINING images only (80/20 split): is a crop placed by the first view's learned attention better than the central crop?
An attentive probe is trained on the 224px view of the 80%; its attention gives a box per image; the box is cut from the original photograph at full detail."""
import json, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.argv, ARGS = ["x"], sys.argv[1:]; sys.path[:0] = ["data/logs"]
import io, attend as A, final3 as X
from PIL import Image
from torch.utils.data import DataLoader, Dataset
open("/proc/self/oom_score_adj", "w").write("1000")  # if memory runs out, this job goes first
HP = [(lr, wd) for lr in (1e-3, 2.5e-3, 5e-3, 1e-2) for wd in (0.03, 0.3)]; ds, EP = ARGS[0], 30; t0 = time.time()
Y = np.load(f"data/full/{ds}__labels.npy"); C = int(Y.max()) + 1; r = np.random.default_rng(100); val = np.zeros(len(Y), bool)
for c in range(C): i = r.permutation(np.flatnonzero(Y == c)); val[i[:max(1, round(len(i) * 0.2))]] = True
tr, va = np.flatnonzero(~val), np.flatnonzero(val); yt = torch.from_numpy(Y).cuda(); full = [np.load(f"data/full/{ds}__train{f}.npy", mmap_mode="r") for f in ("", "f")]
S0 = {"g224": slice(0, 260), "c224": slice(260, 520), "g308": slice(520, 1008)}; 
def pick(n):  # straight to the GPU in small pieces, never a full copy in main memory
    out = []
    for f in full:
        z = torch.empty(len(Y), S0[n].stop - S0[n].start, 384, dtype=torch.float16, device="cuda")
        for i in range(0, len(Y), 256): z[i:i + 256] = torch.from_numpy(np.ascontiguousarray(f[i:i + 256, S0[n]])).cuda()
        out.append(z)
    return out

def train(Z, seed=0):
    """8 settings of a 32-query attentive probe on one view. Z: [plain, mirrored] tokens (patches, then 4 CLS). Returns held-out probabilities of the best setting and that run's weights."""
    n = Z[0].shape[1] - 4; A.VP, A.VC = [slice(0, n)], [slice(n, n + 4)]; s = Z[0][torch.from_numpy(np.sort(np.random.default_rng(5).permutation(tr)[:1500])).cuda()].float(); mu, sd = s.mean(0, keepdim=True), s.std(0, keepdim=True)
    mu[:, :n], sd[:, :n] = s[:, :n].mean((0, 1)), s[:, :n].std((0, 1)); del s; bpe = len(tr) // 128; q = A.Runs(lambda: A.Probe(384, C, [0], 32), HP, EP * bpe, "cuda"); g = np.random.default_rng(seed)
    for _ in range(EP):
        p = g.permutation(tr)
        for b in range(bpe): i = torch.from_numpy(p[b * 128:(b + 1) * 128]).cuda(); f = (torch.rand(128, device="cuda") < .5).view(-1, 1, 1); q.step((torch.where(f, Z[1][i], Z[0][i]).float() - mu) / sd, yt[i])
    q.base.eval(); v = torch.from_numpy(va).cuda()
    with torch.no_grad(): P = torch.cat([q.E(q.P, (Z[0][i].float() - mu) / sd)[:, :, 0].softmax(-1) for i in v.split(256)], 1)
    acc = (P.argmax(-1) == yt[v]).float().mean(1); j = int(acc.argmax()); return acc[j].item() * 100, P[j], {k: w[j].clone() for k, w in q.P.items()}, (mu, sd, n)

def boxes(w, st, Z):
    """Mean attention of all queries on the 16 x 16 patches of the plain 224px view, above-average part only -> centre and side of a square, as fractions of that view."""
    mu, sd, n = st; out = []
    for z in Z[0].split(512):
        x = A.ln((z.float() - mu) / sd); a = (x[:, :n] @ (w["p.q"] + w["p.e"][0]).T * w["p.t"] + w["p.b"][0]).softmax(1).mean(-1); a = (a - a.mean(1, keepdim=True)).clamp_min(0); a = a / a.sum(1, keepdim=True); g = (torch.arange(16, device="cuda") + .5) / 16; m = a.view(-1, 16, 16); px, py = m.sum(1), m.sum(2); cx, cy = (px * g).sum(1), (py * g).sum(1)
        sx, sy = ((px * (g - cx[:, None]) ** 2).sum(1)).sqrt(), ((py * (g - cy[:, None]) ** 2).sum(1)).sqrt(); out.append(torch.stack([cx, cy, 4 * torch.maximum(sx, sy)], 1))
    return torch.cat(out).cpu().numpy()

class Crop(Dataset):
    def __init__(s, B): s.d, s.B = X.Pack(ds, "train", 308), B
    def __len__(s): return len(s.d)
    def __getitem__(s, i):
        d = s.d; d.f = np.memmap(d.p, np.uint8, "r") if d.f is None else d.f; im = Image.open(io.BytesIO(d.f[d.off[i]:d.off[i + 1]].tobytes())).convert("RGB"); w, h = im.size; q = min(w, h) * 224 / 256; x0, y0 = (w - q) / 2, (h - q) / 2; o = []
        for cx, cy, f in s.B[i]: cx, cy = np.clip([cx, cy], f / 2, 1 - f / 2); o.append(torch.from_numpy(np.array(im.resize((224, 224), 3, box=(x0 + q * (cx - f / 2), y0 + q * (cy - f / 2), x0 + q * (cx + f / 2), y0 + q * (cy + f / 2))))).permute(2, 0, 1))
        return tuple(o)

R, P = {}, {}
Z = pick("g224"); R["g224"], P["g224"], w, st = train(Z); b = boxes(w, st, Z); side = b[:, 2]; print(f"{ds}: first view {R['g224']:.2f}; attention box side median {np.median(side):.2f} (10-90%: {np.quantile(side, .1):.2f}-{np.quantile(side, .9):.2f}), centre moves {np.abs(b[:, :2] - .5).mean():.3f}, {time.time() - t0:.0f}s", flush=True); del Z
box = {"aimed, own size": np.c_[b[:, :2], np.clip(side, .35, .8)], "aimed, 0.72": np.c_[b[:, :2], np.full(len(b), .72)], "aimed, 0.5": np.c_[b[:, :2], np.full(len(b), .5)], "centre, 0.5": np.c_[np.full((len(b), 2), .5), np.full(len(b), .5)]}
tok = X.Tokens("dinov2")
def crops(b):
    T = [torch.empty(len(Y), 260, 384, dtype=torch.float16, device="cuda") for _ in range(2)]; n = 0
    for (v,) in DataLoader(Crop(b[:, None]), 128, num_workers=8, pin_memory=True):
        for f in (0, 1):
            z = (v.cuda().float() / 255 - tok.mean) / tok.std
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16): c, p, c4 = X.E.encode(tok.m, z.flip(-1) if f else z)
            T[f][n:n + len(v)] = torch.cat([p.half(), c4.half()], 1)
        n += len(v)
    return T
for k in ("c224", "g308"): R[k], P[k], *_ = train(pick(k)); torch.cuda.empty_cache()
for k in box: R[k], P[k], *_ = train(crops(box[k])); torch.cuda.empty_cache(); print(f"  {k} {R[k]:.2f} {time.time() - t0:.0f}s", flush=True)
v = yt[torch.from_numpy(va).cuda()]; comb = lambda ks: (sum(P[k].clamp_min(1e-8).log() for k in ks).argmax(-1) == v).float().mean().item() * 100
out = {"set": ds, "single": {k: round(x, 2) for k, x in R.items()}, "with 224": {k: round(comb(["g224", k]), 2) for k in ("c224", "g308", *box)}, "three views": {k: round(comb(["g224", k, "g308"]), 2) for k in ("c224", *box)}, "held_out": len(va)}
json.dump(out, open(f"data/logs/r3/aim_{ds}.json", "w"), indent=1); [print(f"{ds:12s} {k:12s} {x}", flush=True) for k, x in out.items() if k != "set"]; print(f"{time.time() - t0:.0f}s")
