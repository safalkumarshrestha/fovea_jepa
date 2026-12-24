"""ImageNet training shards -> pieces in the pool on the fast disk (pool.py) plus an index. Resumable per shard; a shard is deleted only after all its pieces were read back and compared and the index is saved."""
import glob, os, re, subprocess, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path[:0] = ["data/logs"]; import pool
open("/proc/self/oom_score_adj", "w").write("1000"); SRC, D, WANT = (sys.argv[1:3] + [int(sys.argv[3])]) if len(sys.argv) > 3 else ("data/imagenet/train", "data/pack/imagenet__train", 294); st = D + ".pool.state.npz"; t0 = time.time()
if os.path.exists(D + ".npz"): raise SystemExit("already packed")
z = dict(np.load(st)) if os.path.exists(st) else {"done": np.array([], "U80"), "a": np.zeros(0, np.int64), "b": np.zeros(0, np.int64), "y": np.zeros(0, np.int64), "files": np.array([], "U80"), "seg": np.zeros(0, np.int32), "at": np.zeros(0, np.int64)}
left = [p for p in sorted(glob.glob(SRC + "/*.parquet")) if os.path.basename(p) not in set(z["done"])]; assert len(left) + len(z["done"]) == WANT, (len(left), len(z["done"]))
def slow(p): m = re.search(r"\s0:\s+\d+\.\.\s*\d+:\s+(\d+)\.\.", subprocess.run(["filefrag", "-v", p], capture_output=True, text=True).stdout); return bool(m) and int(m[1]) >= pool.N
left.sort(key=lambda p: (slow(p), p)); S = pool.Store(); files = [str(f) for f in z["files"]]; print(len(left), "shards to do,", sum(map(slow, left)), "of them on the slow disk", flush=True)  # those on the fast disk first: deleting them makes room
for n, p in enumerate(left):
    a0 = len(z["at"]) * pool.SIZE; w = pool.Writer(S); t = pq.read_table(p, columns=["jpeg", "label"]); L = []
    for x in t["jpeg"]: b = x.as_py(); w.add(b); L.append(len(b))
    w.flush(); e = a0 + np.cumsum(L); [files.append(q) for q, _ in w.at if q not in files]
    z = {"done": np.append(z["done"], os.path.basename(p)), "a": np.r_[z["a"], e - L], "b": np.r_[z["b"], e], "y": np.r_[z["y"], t["label"].to_numpy()], "files": np.array(files), "seg": np.r_[z["seg"], np.array([files.index(q) for q, _ in w.at], np.int32)], "at": np.r_[z["at"], np.array([o for _, o in w.at], np.int64)]}
    np.savez(st + ".tmp", **z); os.replace(st + ".tmp.npz", st); fd = os.open(st, os.O_RDONLY); os.fsync(fd); os.close(fd); os.remove(p)
    if n % 20 == 0: print(f"{len(z['done'])}/{WANT} {len(z['y'])} images {time.time() - t0:.0f}s, {S.slow} of {S.n} pieces on the slow disk", flush=True)
c = np.bincount(z["y"]); assert WANT != 294 or len(z["y"]) == 1281167 and len(c) == 1000 and c.min() == 732 and c.max() == 1300, (len(z["y"]), len(c), c.min(), c.max())
np.savez(D + ".pool.npz", files=z["files"], seg=z["seg"], at=z["at"]); np.savez(D + ".npz", off=z["a"], end=z["b"], y=z["y"]); os.remove(st); S.close(); print(S.n, 'pieces,', S.slow, 'on the slow disk'); print(f"imagenet train packed: {len(z['y'])} images, {c.min()}-{c.max()} per class, {(z['b'] - z['a']).sum() / 1e9:.1f} GB", flush=True)
