"""ImageNet-V2 (matched frequency), -R and -A as packed test sets with ImageNet-1k class numbers. The original files are kept byte by byte."""
import glob, json, os, sys, tarfile
import numpy as np, pyarrow.parquet as pq, timm
W = [l.strip() for l in open(os.path.join(os.path.dirname(timm.__file__), "data/_info/imagenet_synsets.txt"))]; assert len(W) == 1000 and W == sorted(W); I = {w: i for i, w in enumerate(W)}
def v2():
    with tarfile.open("data/new/imagenet_v2/imagenetv2-matched-frequency.tar.gz") as t:
        for m in t:
            if m.isfile() and m.name.lower().endswith((".jpeg", ".jpg", ".png")): yield t.extractfile(m).read(), int(m.name.split("/")[-2])
def r():
    for p in sorted(glob.glob("data/new/imagenet_r/test/*.parquet")):
        for b in pq.ParquetFile(p).iter_batches(256, columns=["image", "wnid"]):
            for x in b.to_pylist(): yield x["image"]["bytes"], I[x["wnid"]]
def a():
    for p in sorted(glob.glob("data/new/imagenet_a/data/*.parquet")):
        for b in pq.ParquetFile(p).iter_batches(256):
            for x in b.to_pylist(): yield x["image"]["bytes"], AMAP[x["label"]]
if "look" in sys.argv: d = json.load(open("data/new/imagenet_a/dataset_infos.json")); f = next(iter(d.values()))["features"]["label"]; print(str(f)[:1500]); print(open("data/new/imagenet_a/README.md").read()[:1500]); raise SystemExit
f = next(iter(json.load(open("data/new/imagenet_a/dataset_infos.json")).values()))["features"]["label"]; AMAP = [I[w] if w in I else None for w in f["names"]]
for n, g, size, k in (("imagenet_v2", v2, 10000, 1000), ("imagenet_r", r, 30000, 200), ("imagenet_a", a, 7500, 200)):
    d = f"data/pack/{n}__test"; off, Y = [0], []
    with open(d + ".bin", "wb") as h:
        for b, y in g(): h.write(b); off.append(off[-1] + len(b)); Y.append(y)
    Y = np.array(Y, np.int64); assert len(Y) == size and len(np.unique(Y)) == k and Y.max() < 1000, (n, len(Y), len(np.unique(Y))); np.savez(d + ".npz", off=np.array(off, np.int64), y=Y); print(n, len(Y), "images", len(np.unique(Y)), "classes", f"{off[-1] / 1e9:.2f} GB", flush=True)
