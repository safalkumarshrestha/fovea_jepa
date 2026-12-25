"""ImageNet part of round 4: innet3.py (protocol, views, tuning, three seeds, one test pass) with the heads of rounds 4 and 4b added."""
import functools, os, sys
sys.path[:0] = ["data/logs", "benchmarks/verification"]
import ask, attend as A, grid, innet3 as I
old = I.heads

def heads():
    H = old(); a = [1, 2, 3.858]
    for n, kw in ask.NEW4.items(): H[n] = ((lambda kw: lambda D, C: ask.Ask(D, C, **kw))(kw), a)
    return H | {n: (f, a) for n, f in grid.NEW4B.items()}

I.heads = heads
if os.environ.get("FOVEA_CHUNK"): A.vmap = functools.partial(A.vmap, chunk_size=int(os.environ["FOVEA_CHUNK"]))  # fewer settings at the same time, to fit in memory
if __name__ == "__main__": I.main()
