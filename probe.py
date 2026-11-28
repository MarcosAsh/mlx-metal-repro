# Metal vs CPU for winograd 2D and small-kd 3D convs with lo != hi padding.
import itertools
import sys

import mlx.core as mx

print(mx.__version__, mx.default_device())


def err(x, w, lo, hi, **kw):
    g = mx.conv_general(x, w, padding=(lo, hi), stream=mx.gpu, **kw)
    c = mx.conv_general(x, w, padding=(lo, hi), stream=mx.cpu, **kw)
    mx.eval(g, c)
    if g.shape != c.shape:
        return float("inf")
    return mx.abs(g - c).max().item()


def winograd():
    print("== winograd 2D 3x3 stride 1, C=O=128 (tol 1e-2)")
    pads = [
        ((0, 0), (0, 0)),
        ((1, 1), (1, 1)),
        ((2, 2), (2, 2)),
        ((0, 0), (1, 1)),
        ((0, 0), (2, 2)),
        ((0, 0), (1, 0)),
        ((0, 0), (0, 1)),
        ((0, 0), (0, 2)),
        ((0, 0), (2, 0)),
        ((1, 1), (2, 2)),
        ((1, 1), (3, 3)),
        ((1, 0), (2, 1)),
        ((1, 1), (0, 0)),
        ((2, 2), (0, 0)),
        ((2, 2), (1, 1)),
        ((0, 1), (1, 0)),
    ]
    for lo, hi in pads:
        bad = tot = 0
        worst = 0.0
        fails = []
        for N, S in itertools.product((1, 2), (64, 65, 66, 67, 68, 70)):
            mx.random.seed(N * 100 + S)
            x = mx.random.normal((N, S, S, 128))
            w = mx.random.normal((128, 3, 3, 128)) * 0.05
            e = err(x, w, list(lo), list(hi))
            tot += 1
            if e > 1e-2:
                bad += 1
                fails.append((N, S))
            worst = max(worst, e)
        print(f"  lo={lo} hi={hi}: {bad}/{tot} wrong, max err {worst:.3g} {fails}")


def small_kd():
    print("== small-kd 3D, N=1, C=O=16, 3x3 spatial pad 1 (tol 1e-3)")
    for lo, hi in ((0, 0), (1, 1), (1, 0), (0, 1), (0, 2), (0, 3)):
        bad = tot = 0
        worst = 0.0
        fails = []
        for kd, D, rep in itertools.product((1, 2, 3), (4, 9), range(3)):
            if D + lo + hi < kd:
                continue
            mx.random.seed(kd * 1000 + D * 10 + rep)
            x = mx.random.normal((1, D, 12, 12, 16))
            w = mx.random.normal((16, kd, 3, 3, 16)) * 0.1
            e = err(x, w, [lo, 1, 1], [hi, 1, 1])
            tot += 1
            if e > 1e-3:
                bad += 1
                fails.append((kd, D, rep))
            worst = max(worst, e)
        print(f"  depth lo={lo} hi={hi}: {bad}/{tot} wrong, max err {worst:.3g} {fails}")


def minimal():
    print("== minimal repros")
    # Winograd needs C%32, O%32, C+O>=256, N*H*W>=4096.
    mx.random.seed(0)
    x = mx.random.normal((1, 64, 64, 128))
    w = mx.random.normal((128, 3, 3, 128)) * 0.05
    for lo, hi in (([0, 0], [1, 1]), ([0, 0], [2, 2]), ([0, 0], [0, 1]), ([0, 0], [1, 0])):
        print(f"  winograd x{x.shape} lo={lo} hi={hi}: max err {err(x, w, lo, hi):.3g}")
    # Ones input: the right answer at the last output row is known.
    x1 = mx.ones((1, 64, 64, 128))
    w1 = mx.ones((128, 3, 3, 128))
    g = mx.conv_general(x1, w1, padding=([0, 0], [1, 1]), stream=mx.gpu)
    c = mx.conv_general(x1, w1, padding=([0, 0], [1, 1]), stream=mx.cpu)
    print("  winograd ones lo=0 hi=1 out[0,-1,-1,0] gpu", g[0, -1, -1, 0].item(),
          "cpu", c[0, -1, -1, 0].item(), "out[0,0,0,0] gpu", g[0, 0, 0, 0].item())

    mx.random.seed(0)
    x = mx.random.normal((1, 4, 8, 8, 16))
    w = mx.random.normal((16, 2, 1, 1, 16)) * 0.1
    print(f"  small-kd x{x.shape} w{w.shape} depth hi=1: max err "
          f"{err(x, w, [0, 0, 0], [1, 0, 0]):.3g}")
    x1 = mx.ones((1, 2, 1, 1, 16))
    w1 = mx.ones((16, 2, 1, 1, 16))
    g = mx.conv_general(x1, w1, padding=([0, 0, 0], [1, 0, 0]), stream=mx.gpu)
    c = mx.conv_general(x1, w1, padding=([0, 0, 0], [1, 0, 0]), stream=mx.cpu)
    print("  small-kd ones D=2 KD=2 hi=1 gpu", g[0, :, 0, 0, 0].tolist(),
          "cpu", c[0, :, 0, 0, 0].tolist())


which = sys.argv[1:] or ["winograd", "small_kd", "minimal"]
for name in which:
    globals()[name]()
