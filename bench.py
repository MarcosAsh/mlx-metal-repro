# Time the conv paths the two padding fixes can touch.
import time

import mlx.core as mx


def bench(name, x, w, lo, hi, iters=30):
    f = lambda: mx.conv_general(x, w, padding=(lo, hi))
    for _ in range(5):
        mx.eval(f())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(f())
        ts.append(time.perf_counter() - t0)
    ts.sort()
    print(f"{name:52s} lo={lo} hi={hi}: median {1e3 * ts[len(ts) // 2]:.3f} ms")


mx.random.seed(0)
for N, S in ((1, 64), (8, 64), (4, 128)):
    x = mx.random.normal((N, S, S, 128))
    w = mx.random.normal((128, 3, 3, 128)) * 0.05
    for lo, hi in (([1, 1], [1, 1]), ([0, 0], [0, 0]), ([0, 0], [1, 1]), ([1, 1], [0, 0])):
        bench(f"winograd 2D N={N} {S}x{S} C=O=128", x, w, lo, hi)

for D, S, C in ((8, 32, 32), (16, 64, 64)):
    x = mx.random.normal((1, D, S, S, C))
    w = mx.random.normal((C, 3, 3, 3, C)) * 0.05
    for lo, hi in (
        ([0, 1, 1], [0, 1, 1]),
        ([0, 1, 1], [1, 1, 1]),
        ([0, 1, 1], [2, 1, 1]),
        ([1, 1, 1], [1, 1, 1]),
    ):
        bench(f"3D N=1 D={D} {S}x{S} C=O={C} k=3", x, w, lo, hi)
