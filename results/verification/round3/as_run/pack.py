"""Pack the ORIGINAL image files of a dataset into one binary file with an index, so training can read any image quickly. No pixel is changed."""
import glob, io, os, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path[:0] = ["benchmarks/verification"]
NEW = {"dtd": {"train": ["train"], "test": ["test"]}, "sun397": {"train": ["train"], "test": ["test"]}, "resisc45": {"train": ["train", "validation"], "test": ["test"]}}
OLD = ("cub200", "cars", "aircraft", "oxford_pets", "food101", "flowers102")

def rows(ds, split):
    if ds in NEW:
        for part in NEW[ds][split]:
            for p in sorted(glob.glob(f"data/new/{ds}/**/{part}-*.parquet", recursive=True)):
                for b in pq.ParquetFile(p).iter_batches(256, columns=["image", "label"]):
                    for r in b.to_pylist(): yield r["image"]["bytes"], r["label"]
        return
    import extract_features as E
    d = E.load_split(ds, split, "data")
    if isinstance(d, E.HFImages):
        from datasets import Image
        for r in d.hf.cast_column("image", Image(decode=False)): yield r["image"]["bytes"] or open(r["image"]["path"], "rb").read(), r["label"]
        return
    for q in (d.datasets if hasattr(d, "datasets") else [d]):
        files = getattr(q, "_images", None) or q._image_files
        for f, y in zip(files, q._labels): yield open(f, "rb").read(), y

for ds in sys.argv[1:]:
    os.makedirs("data/pack", exist_ok=True)
    for sp in ("train", "test"):
        dst = f"data/pack/{ds}__{sp}"; t0 = time.time()
        if os.path.exists(dst + ".npz"): continue
        off, Y = [0], []
        with open(dst + ".bin", "wb") as f:
            for b, y in rows(ds, sp): f.write(b); off.append(off[-1] + len(b)); Y.append(y)
        Y = np.array(Y, np.int64); assert Y.min() == 0 and len(np.unique(Y)) == Y.max() + 1, (ds, sp, Y.min(), Y.max(), len(np.unique(Y)))
        np.savez(dst + ".npz", off=np.array(off, np.int64), y=Y); n = np.bincount(Y); print(f"{ds} {sp}: {len(Y)} images, {Y.max() + 1} classes, {n.min()}-{n.max()} per class, {off[-1] / 1e9:.2f} GB, {time.time() - t0:.0f}s", flush=True)
