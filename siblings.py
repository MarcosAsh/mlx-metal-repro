# Metal vs CPU stream for winograd 2D and small-kd 3D with asymmetric padding.
import itertools
import mlx.core as mx

mx.random.seed(0)


def err(x, w, lo, hi):
    g = mx.conv_general(x, w, padding=(lo, hi), stream=mx.gpu)
    c = mx.conv_general(x, w, padding=(lo, hi), stream=mx.cpu)
    if g.shape != c.shape:
        return float("inf")
    return mx.abs(g - c).max().item()


print("winograd 2D (3x3, stride 1, C=O=128), wrong / total, max err")
pads = (
    ((0, 0), (0, 0)),
    ((1, 1), (1, 1)),
    ((0, 0), (1, 1)),
    ((0, 0), (2, 2)),
    ((0, 0), (0, 2)),
    ((0, 0), (2, 0)),
    ((1, 1), (2, 2)),
    ((1, 1), (3, 3)),
    ((2, 2), (0, 0)),
    ((2, 2), (1, 1)),
)
for lo, hi in pads:
    bad = tot = 0
    worst = 0.0
    for N, S in itertools.product((1, 2), (64, 65, 66, 67, 68, 70)):
        x = mx.random.normal((N, S, S, 128))
        w = mx.random.normal((128, 3, 3, 128)) * 0.05
        e = err(x, w, list(lo), list(hi))
        tot += 1
        bad += e > 1e-2
        worst = max(worst, e)
    print(f"  pad lo={lo} hi={hi}: {bad}/{tot}, max err {worst:.3g}")

print("small-kd 3D (N=1, C=O=16, 3x3 spatial), wrong / total, max err")
for lo, hi in ((0, 0), (1, 1), (1, 0), (0, 1), (0, 2), (0, 3)):
    bad = tot = 0
    worst = 0.0
    for kd, D, rep in itertools.product((1, 2, 3), (4, 9), range(3)):
        if D + lo + hi < kd:
            continue
        x = mx.random.normal((1, D, 12, 12, 16))
        w = mx.random.normal((16, kd, 3, 3, 16)) * 0.1
        e = err(x, w, [lo, 1, 1], [hi, 1, 1])
        tot += 1
        bad += e > 1e-3
        worst = max(worst, e)
    print(f"  depth pad ({lo},{hi}): {bad}/{tot}, max err {worst:.3g}")
