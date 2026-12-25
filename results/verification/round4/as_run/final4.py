"""Round 4 tests: final3.py with the heads of rounds 4 and 4b added. The protocol, views and test-once rule are those of final3.py. FOVEA_WIDE=1 tunes every head with the weight decays of round 4c."""
import functools, os, sys
sys.path[:0] = ["data/logs", "benchmarks/verification"]
import ask, attend as A, final3 as X, grid
old = X.heads

def heads(hi):
    a = [1, 2, 2 + hi]; H = old(hi)
    for n, kw in ask.NEW4.items(): H[n] = ((lambda kw: lambda D, C: ask.Ask(D, C, **kw))(kw), a)
    return H | {n: (f, a) for n, f in grid.NEW4B.items()}

X.heads = heads
if os.environ.get("FOVEA_WIDE"): X.HP = [(lr, wd) for lr in (1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2) for wd in (0.3, 1.0, 3.0)]
if os.environ.get("FOVEA_CHUNK"): A.vmap = functools.partial(A.vmap, chunk_size=int(os.environ["FOVEA_CHUNK"]))  # fewer settings at the same time, to fit in memory
if __name__ == "__main__": X.main()
