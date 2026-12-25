"""Pack the three datasets that were never used in this project (original files, no pixel changed). Reads the official archives directly; nothing is unpacked to disk.
dogs: official split. caltech256: 60 images per class to train, all others to test, without the clutter class (the usual protocol). places: 200 training images per class, the official 36,500 validation images to test."""
import io, os, sys, tarfile, time
import numpy as np
R = "data/new4"; os.makedirs("data/pack", exist_ok=True)

def write(ds, sp, items):  # items: (bytes, label)
    dst = f"data/pack/{ds}__{sp}"; off, Y = [0], []
    with open(dst + ".bin", "wb") as f:
        for b, y in items: f.write(b); off.append(off[-1] + len(b)); Y.append(y)
    Y = np.array(Y, np.int64); n = np.bincount(Y); assert n.min() > 0; np.savez(dst + ".npz", off=np.array(off, np.int64), y=Y); print(f"{ds} {sp}: {len(Y)} images, {len(n)} classes, {n.min()}-{n.max()} per class, {off[-1] / 1e9:.2f} GB", flush=True)

def stream(path, want):  # want: name in the archive -> label; yields in archive order
    left = len(want)
    with tarfile.open(path, "r|") as t:
        for i, m in enumerate(t):
            if m.isfile() and m.name.lstrip("./") in want: yield t.extractfile(m).read(), want[m.name.lstrip("./")]; left -= 1
            if i % 1000 == 0: t.members = []
    assert left == 0, (path, left, "not found")

def dogs():
    from scipy.io import loadmat
    with tarfile.open(f"{R}/dogs/lists.tar") as t:
        for sp in ("train", "test"):
            z = loadmat(io.BytesIO(t.extractfile([m for m in t.getmembers() if m.name.endswith(f"{sp}_list.mat")][0]).read())); want = {"Images/" + str(f[0][0]): int(y[0]) - 1 for f, y in zip(z["file_list"], z["labels"])}; yield sp, want
def run_dogs():
    for sp, want in dogs(): write("dogs", sp, stream(f"{R}/dogs/images.tar", want))

def run_caltech256():
    p = f"{R}/caltech256/256_ObjectCategories.tar"
    with tarfile.open(p) as t: names = sorted(m.name.lstrip("./") for m in t if m.isfile() and m.name.lower().endswith(".jpg") and not m.name.split("/")[-2].startswith("257"))
    cls = sorted({n.split("/")[-2] for n in names}); assert len(cls) == 256; r = np.random.default_rng(0); tr, te = {}, {}
    for c, k in enumerate(cls): q = [n for n in names if n.split("/")[-2] == k]; i = r.permutation(len(q)); tr |= {q[j]: c for j in i[:60]}; te |= {q[j]: c for j in i[60:]}
    write("caltech256", "train", stream(p, tr)); write("caltech256", "test", stream(p, te))

def run_places():
    L = {}
    with tarfile.open(f"{R}/places/filelist.tar") as t:
        for m in t.getmembers():
            if m.isfile() and os.path.basename(m.name) in ("places365_train_standard.txt", "places365_val.txt"): L[os.path.basename(m.name)] = [q.split() for q in t.extractfile(m).read().decode().splitlines()]
    y = np.array([int(q[1]) for q in L["places365_train_standard.txt"]]); r = np.random.default_rng(0); tr = {}
    for c in range(365): tr |= {"data_256" + L["places365_train_standard.txt"][j][0]: c for j in r.permutation(np.flatnonzero(y == c))[:200]}
    write("places", "test", stream(f"{R}/places/val_256.tar", {"val_256/" + n: int(c) for n, c in L["places365_val.txt"]})); write("places", "train", stream(f"{R}/places/train_256.tar", tr))

for ds in sys.argv[1:]: t0 = time.time(); globals()[f"run_{ds}"](); print(f"{ds} done {time.time() - t0:.0f}s", flush=True)
