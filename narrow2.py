"""Split the reshape/transpose chain on the Metal conv3d output with O=240."""

import mlx.core as mx
import numpy as np

print("mlx", mx.__version__, "metal", mx.metal.is_available(), flush=True)
rng = np.random.default_rng(0)
K = (4, 5, 6)


def run(dev, c, o, fn):
    x = mx.array(rng_x[c])
    w = mx.array(rng_w[(c, o)])
    with mx.stream(dev):
        y = fn(mx.conv_general(x, w, stride=list(K)))
        mx.eval(y)
    return np.array(y)


def split8(p):
    b, gd, gh, gw, o = p.shape
    return p.reshape(b, gd, gh, gw, *K, o // 120)


STEPS = {
    "reshape 8d": split8,
    "reshape 8d then back": lambda p: split8(p).reshape(p.shape),
    "reshape 8d, transpose": lambda p: mx.transpose(
        split8(p), (0, 1, 4, 2, 5, 3, 6, 7)
    ),
    "reshape 8d, swap last two": lambda p: mx.swapaxes(split8(p), -1, -2),
    "reshape 6d, transpose": lambda p: mx.transpose(
        p.reshape(*p.shape[:4], 2, -1), (0, 4, 1, 2, 3, 5)
    ),
    "reshape 2d, transpose": lambda p: p.reshape(-1, p.shape[-1]).T,
    "contiguous, reshape 8d, transpose": lambda p: mx.transpose(
        split8(mx.contiguous(p)), (0, 1, 4, 2, 5, 3, 6, 7)
    ),
    "reshape 8d, + 0": lambda p: split8(p) + 0,
}

rng_x, rng_w = {}, {}
for c, o in [(2, 240), (2, 120), (16, 240), (1, 120), (4, 480)]:
    rng_x[c] = rng.standard_normal((2, 12, 15, 18, c)).astype("float32")
    rng_w[(c, o)] = rng.standard_normal((o, *K, c)).astype("float32")
    print(f"C={c} O={o}", flush=True)
    for name, fn in STEPS.items():
        if name != "reshape 2d, transpose" and o % 120:
            continue
        g, cpu = run(mx.gpu, c, o, fn), run(mx.cpu, c, o, fn)
        bad = int((~np.isclose(g, cpu, rtol=1e-4, atol=1e-4)).sum())
        print(f"  {name}: {bad}/{g.size} wrong", flush=True)
