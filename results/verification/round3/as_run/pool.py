"""Image files as 4 MB pieces inside large files that all lie on the fast disk (ext4 would put large files on the slow one).
A dataset split is stored as 4 MB pieces inside pool files; data/pack/<name>.pool.npz says where each piece is. Bytes are unchanged and every piece is read back and compared."""
import ctypes, fcntl, glob, os, re, struct, subprocess, sys, time
import numpy as np
SIZE, N, POOL = 4 << 20, 61714432, "data/pool"  # blocks below N are on the fast disk
_libc = ctypes.CDLL(None, use_errno=True); _libc.sync_file_range.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]

def blocks(fd, start, length):
    """Highest disk block used by a byte range of a file (N or more: slow disk), or None where nothing is allocated."""
    b = bytearray(struct.pack("=QQIIII", start, length, 0, 0, 256, 0) + bytes(56 * 256)); fcntl.ioctl(fd, 0xC020660B, b); n = struct.unpack_from("=I", b, 20)[0]; e = [struct.unpack_from("=QQQ", b, 32 + 56 * k) for k in range(n)]
    return max((p + l) // 4096 for _, p, l in e) if e else None

def free(): f = {}; [f.__setitem__(int(m[1]) // 16, f.get(int(m[1]) // 16, 0) + int(m[2])) for m in re.finditer(r"#(\d+)\s*:\s*(\d+)", open("/proc/fs/ext4/dm-0/mb_groups").read()) if int(m[1]) < N // 32768]; return f

class Store:
    """Appends pieces to pool files. A file starts in a folder that lies in a free region of the fast disk and grows there; when a piece lands elsewhere it is cut off again and the next region is used."""
    def __init__(s): s.dirs, s.fd, s.n, s.slow, s.tries = [], None, 0, 0, 0
    def folders(s):
        os.makedirs(POOL, exist_ok=True); subprocess.run(["chattr", "+T", POOL], check=True); f, c, rest = free(), {}, []
        for k in range(1500):  # ext4 spreads these folders over the whole disk; keep one per free region of the fast part
            d = f"{POOL}/{time.time_ns()}_{k}"; os.mkdir(d); g = (os.stat(d).st_ino - 1) // 8192 // 16
            if g in f and g not in c and f[g] * 4096 > 2e8: c[g] = d
            else: rest.append(d)
        [os.rmdir(d) for d in rest]; s.dirs = [c[g] for g in sorted(c, key=lambda g: -f[g])]; print(f"  {len(s.dirs)} free regions on the fast disk, {sum(f.values()) * 4096 / 1e9:.0f} GB free", flush=True)
    def next(s, b):
        """Open a new file whose first piece is b; False if no region is left."""
        while True:
            if not s.dirs:
                if s.tries >= 2: return False
                s.tries += 1; os.sync(); time.sleep(6); s.folders(); continue
            d = s.dirs.pop(0); s.path = d + "/pool"; open(s.path, "wb").write(b); fd = os.open(s.path, os.O_RDONLY); _libc.sync_file_range(fd, 0, 0, 7); os.close(fd)  # flushed while NOT open for writing: only then is it placed near its folder
            fd = os.open(s.path, os.O_RDWR)
            if (blocks(fd, 0, SIZE) or N + 1) <= N: s.fd, s.end, s.tries = fd, 0, 0; return True
            os.close(fd); os.remove(s.path); os.rmdir(d)
    def write(s, b):
        while True:
            if s.fd is None:
                if not s.next(b): s.path = f"data/pool_slow_{os.getpid()}"; s.fd, s.end = os.open(s.path, os.O_RDWR | os.O_CREAT), 0; print("  fast disk full, going on on the slow disk", flush=True)
            fd, o = s.fd, s.end; full = b + bytes(SIZE - len(b)); assert os.pwrite(fd, full, o) == SIZE and _libc.sync_file_range(fd, o, SIZE, 7) == 0; fast = (blocks(fd, o, SIZE) or N + 1) <= N
            if not fast and "slow" not in s.path: os.ftruncate(fd, o); os.close(fd); s.fd = None; continue
            os.posix_fadvise(fd, o, SIZE, os.POSIX_FADV_DONTNEED); assert os.pread(fd, SIZE, o) == full, (s.path, o); s.end += SIZE; s.n += 1; s.slow += not fast; return s.path, o
    def close(s): [os.rmdir(d) for d in s.dirs]; s.dirs = []

class Writer:
    def __init__(s, store): s.s, s.buf, s.at = store, bytearray(), []
    def add(s, b):
        s.buf += b
        while len(s.buf) >= SIZE: s.flush(SIZE)
    def flush(s, n=None):
        b = bytes(s.buf[:n]); del s.buf[:n]
        if b: s.at.append(s.s.write(b))

def save(dst, at):
    files = sorted({p for p, _ in at}); i = {p: k for k, p in enumerate(files)}; os.sync(); np.savez(dst + ".tmp.npz", files=np.array(files), seg=np.array([i[p] for p, _ in at], np.int32), at=np.array([o for _, o in at], np.int64)); os.replace(dst + ".tmp.npz", dst)

_map, _fd = {}, {}
def read(path, a, b):
    """Bytes a..b of a packed split, from the pool if it is there, else from the plain file."""
    a, b = int(a), int(b); q = path[:-4] + ".pool.npz"
    if q not in _map: _map[q] = (lambda z: ([str(f) for f in z["files"]], z["seg"], z["at"]))(np.load(q)) if os.path.exists(q) else None
    def fd(p):
        if p not in _fd: _fd[p] = os.open(p, os.O_RDONLY)
        return _fd[p]
    if _map[q] is None: return os.pread(fd(path), b - a, a)
    files, file, at = _map[q]; out = []
    while a < b: k, o = divmod(a, SIZE); n = min(b - a, SIZE - o); out.append(os.pread(fd(files[file[k]]), n, int(at[k]) + o)); a += n
    return b"".join(out)

if __name__ == "__main__":
    try: open("/proc/self/oom_score_adj", "w").write("1000")
    except OSError: pass
    names, sys.argv = sys.argv[1:], sys.argv[:1]; sys.path[:0] = ["data/logs"]; S = Store()
    for t in names:
        p = f"data/pack/{t}__train"; t0 = time.time(); z = np.load(p + ".npz"); off = z["off"]; w = Writer(S)
        if os.path.exists(p + ".pool.npz"): continue
        if t == "sun397" and os.path.isdir("data/new/sun397/data"):  # the original download is on the fast disk, its packed copy is not
            import pack
            for i, (b, y) in enumerate(pack.rows(t, "train")): assert len(b) == off[i + 1] - off[i] and y == z["y"][i], i; w.add(b)
            assert i + 2 == len(off)
        else:
            with open(p + ".bin", "rb") as f:
                while b := f.read(SIZE): w.add(b)
        w.flush(); assert len(w.at) == -(-int(off[-1]) // SIZE); save(p + ".pool.npz", w.at); j = np.random.default_rng(0).permutation(len(off) - 1)[:150]; f = os.open(p + ".bin", os.O_RDONLY); bad = sum(read(p + ".bin", off[i], off[i + 1]) != os.pread(f, int(off[i + 1] - off[i]), int(off[i])) for i in j); os.close(f)
        print(f"{t}: {off[-1] / 1e9:.2f} GB in {time.time() - t0:.0f}s, {bad} of {len(j)} sampled images differ", flush=True); assert not bad
    S.close(); print(f"pool ready: {S.n} pieces, {S.slow} on the slow disk", flush=True)
