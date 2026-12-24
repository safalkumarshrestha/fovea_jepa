"""Download an image-classification dataset in parquet shards, keep only a shrunken copy (short side SIZE, JPEG), delete each original shard.
--square keeps only the central square, which holds every view we use. --raw keeps the original files. Resumable: finished shards are skipped.
Output shards hold: jpeg bytes, label, original width and height. Needs a Hugging Face login for gated sets such as ImageNet-1k."""
import argparse, io, os, re, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import pyarrow as pa, pyarrow.parquet as pq
from PIL import Image, ImageFile
ImageFile.MAXBLOCK = 2 ** 22  # optimize=True needs the whole file in one buffer
from huggingface_hub import HfApi, hf_hub_download

def shrink(a):
    raw, size, q, square = a; im = Image.open(io.BytesIO(raw)); w, h = im.size
    if square:
        s = min(w, h); l, t = (w - s) // 2, (h - s) // 2; o = min(s, size); im = im.convert("RGB").resize((o, o), Image.BICUBIC, box=(l, t, l + s, t + s))
        b = io.BytesIO(); im.save(b, "JPEG", quality=q, subsampling=0, optimize=True); return b.getvalue(), w, h
    if min(w, h) <= size and im.format == "JPEG" and im.mode == "RGB": return raw, w, h  # already small: keep the original bytes
    im = im.convert("RGB"); s = size / min(w, h)
    if s < 1: im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, "JPEG", quality=q, subsampling=0); return b.getvalue(), w, h

def fetch(repo, f, tmp):
    for k in range(20):
        try: t = time.time(); return hf_hub_download(repo, f, repo_type="dataset", local_dir=tmp), time.time() - t
        except Exception as e:
            if "Gated" in type(e).__name__ or k == 19: raise
            print(f"retry {k + 1} for {f}: {type(e).__name__}", flush=True); time.sleep(30)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", default="ILSVRC/imagenet-1k"); ap.add_argument("--prefix", default="data/train-"); ap.add_argument("--out", required=True); ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--quality", type=int, default=92); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--shards", type=int, default=0, help="only the first N shards"); ap.add_argument("--reserve_gb", type=float, default=25); ap.add_argument("--square", action="store_true"); ap.add_argument("--raw", action="store_true"); a = ap.parse_args()
    files = sorted(f for f in HfApi().list_repo_files(a.repo, repo_type="dataset") if f.startswith(a.prefix) and f.endswith(".parquet")); files = files[:a.shards] if a.shards else files; os.makedirs(a.out, exist_ok=True); tmp = os.path.join(a.out, "_download"); n = b0 = b1 = 0; t0 = time.time()
    name = lambda f: os.path.join(a.out, re.sub(r"\W+", "_", os.path.basename(f)[:-8]) + ".parquet"); todo = [f for f in files if not os.path.exists(name(f))]; print(len(files), "files,", len(todo), "to do", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, ThreadPoolExecutor(1) as net:
        ahead = None
        for k, f in enumerate(todo):
            s = os.statvfs(a.out)
            if s.f_bavail * s.f_frsize < a.reserve_gb * 1e9: raise SystemExit(f"stopped: less than {a.reserve_gb} GB free")
            src, dl = (ahead or net.submit(fetch, a.repo, f, tmp)).result(); ahead = net.submit(fetch, a.repo, todo[k + 1], tmp) if k + 1 < len(todo) else None; dst = name(f); t2 = time.time()
            if a.raw: os.replace(src, dst); print(f"{k + 1}/{len(todo)} kept as is, download {dl:.0f}s", flush=True); continue
            tab = pq.read_table(src, columns=["image", "label"]); raw = [r["bytes"] for r in tab["image"].to_pylist()]
            out = list(ex.map(shrink, ((r, a.size, a.quality, a.square) for r in raw), chunksize=32)); assert len(out) == tab.num_rows
            pq.write_table(pa.table({"jpeg": pa.array([o[0] for o in out], pa.binary()), "label": tab["label"].cast(pa.int32()), "w": pa.array([o[1] for o in out], pa.int32()), "h": pa.array([o[2] for o in out], pa.int32())}), dst + ".tmp", compression="none", row_group_size=512)
            os.replace(dst + ".tmp", dst); os.remove(src); n += len(out); b0 += sum(map(len, raw)); b1 += sum(len(o[0]) for o in out)
            print(f"{k + 1}/{len(todo)} {len(out)} images, {b0 / 1e9:.2f} -> {b1 / 1e9:.2f} GB ({b1 / max(n, 1) / 1e3:.0f} KB each), download {dl:.0f}s, shrink {time.time() - t2:.0f}s, total {time.time() - t0:.0f}s", flush=True)
    print("finished", n, "new images")

if __name__ == "__main__": main()
