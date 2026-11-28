# Minimal repros for the two Metal conv padding bugs.
import mlx.core as mx

print(mx.__version__, mx.default_device())


def both(x, w, lo, hi):
    g = mx.conv_general(x, w, padding=(lo, hi), stream=mx.gpu)
    c = mx.conv_general(x, w, padding=(lo, hi), stream=mx.cpu)
    mx.eval(g, c)
    return g, c


# Winograd: ones input and weights, the corner output is C * (taps inside).
x = mx.ones((1, 68, 68, 128))
w = mx.ones((128, 3, 3, 128))
for lo, hi in (([0, 0], [1, 1]), ([1, 1], [1, 1]), ([1, 1], [0, 0])):
    g, c = both(x, w, lo, hi)
    d = mx.abs(g - c)
    bad = mx.argwhere(d[0, :, :, 0] > 1e-3) if hasattr(mx, "argwhere") else None
    print(f"winograd ones 68x68 lo={lo} hi={hi} out {g.shape}: max err {d.max().item():.4g}"
          f" gpu[-1,-1]={g[0, -1, -1, 0].item():.1f} cpu[-1,-1]={c[0, -1, -1, 0].item():.1f}"
          f" bad rows={sorted(set(mx.where(d[0, :, :, 0].max(1) > 1e-3, mx.arange(d.shape[1]), -1).tolist()) - {-1})}")

mx.random.seed(0)
x = mx.random.normal((1, 68, 68, 128))
w = mx.random.normal((128, 3, 3, 128)) * 0.05
for lo, hi in (([0, 0], [1, 1]), ([0, 0], [2, 2]), ([0, 0], [1, 0]), ([0, 0], [0, 1])):
    g, c = both(x, w, lo, hi)
    print(f"winograd randn 68x68 lo={lo} hi={hi}: max err {mx.abs(g - c).max().item():.4g}")

# Small-kd 3D: slice an input out of a larger buffer so the overread hits data.
big = mx.ones((1, 4, 1, 1, 16))
x = big[:, :2]
w = mx.ones((16, 2, 1, 1, 16))
g, c = both(x, w, [0, 0, 0], [1, 0, 0])
print("small-kd ones slice D=2 KD=2 hi=1 gpu", g[0, :, 0, 0, 0].tolist(), "cpu", c[0, :, 0, 0, 0].tolist())
x = mx.ones((1, 2, 1, 1, 16))
g, c = both(x, w, [0, 0, 0], [1, 0, 0])
print("small-kd ones fresh D=2 KD=2 hi=1 gpu", g[0, :, 0, 0, 0].tolist(), "cpu", c[0, :, 0, 0, 0].tolist())

mx.random.seed(0)
big = mx.random.normal((1, 8, 6, 6, 16))
x = big[:, :4]
w = mx.random.normal((16, 3, 3, 3, 16)) * 0.1
for lo, hi in (([0, 1, 1], [1, 1, 1]), ([0, 1, 1], [2, 1, 1]), ([1, 1, 1], [1, 1, 1]), ([0, 1, 1], [0, 1, 1])):
    g, c = both(x, w, lo, hi)
    print(f"small-kd randn slice D=4 KD=3 lo={lo} hi={hi}: max err {mx.abs(g - c).max().item():.4g}")
