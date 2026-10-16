"""Narrow down which op after the Metal conv3d reads its output wrong."""

import mlx.core as mx
import numpy as np

print("mlx", mx.__version__, "metal", mx.metal.is_available(), flush=True)
rng = np.random.default_rng(0)


def conv(dev, x, w, stride, lo, hi):
    with mx.stream(dev):
        return mx.conv_general(x, w, stride=stride, padding=(lo, hi))


def check(name, fn, x, w, stride, lo, hi):
    with mx.stream(mx.gpu):
        g = fn(conv(mx.gpu, x, w, stride, lo, hi))
        mx.eval(g)
    with mx.stream(mx.cpu):
        c = fn(conv(mx.cpu, x, w, stride, lo, hi))
        mx.eval(c)
    g, c = np.array(g), np.array(c)
    bad = int((~np.isclose(g, c, atol=1e-5)).sum())
    print(f"  {name}: {bad}/{g.size} wrong", flush=True)


def evaled(fn):
    def f(p):
        mx.eval(p)
        return fn(p)

    return f


# (input dhwc, kernel dhw, O, stride, lo, hi)
CASES = [
    ((11, 13, 15, 2), (4, 5, 6), 240, [4, 5, 6], [0, 1, 1], [1, 1, 2]),
    ((12, 15, 18, 2), (4, 5, 6), 240, [4, 5, 6], [0, 0, 0], [0, 0, 0]),
    ((9, 12, 15, 2), (3, 4, 5), 120, [3, 4, 5], [0, 0, 0], [0, 0, 0]),
    ((9, 12, 15, 2), (3, 4, 5), 128, [3, 4, 5], [0, 0, 0], [0, 0, 0]),
    ((8, 8, 8, 2), (3, 3, 3), 32, [1, 1, 1], [1, 1, 1], [1, 1, 1]),
    ((8, 8, 8, 16), (3, 3, 3), 32, [1, 1, 1], [1, 1, 1], [1, 1, 1]),
]

for (d, h, w_, c), k, o, stride, lo, hi in CASES:
    print(f"x={(2, d, h, w_, c)} k={k} O={o} stride={stride} lo={lo} hi={hi}")
    x = mx.array(rng.standard_normal((2, d, h, w_, c)).astype("float32"))
    w = mx.array(rng.standard_normal((o, *k, c)).astype("float32"))
    check("identity", lambda p: p, x, w, stride, lo, hi)
    check("+ 0", lambda p: p + 0, x, w, stride, lo, hi)
    check("reshape flat", lambda p: p.reshape(-1), x, w, stride, lo, hi)
    check(
        "reshape split O",
        lambda p: p.reshape(*p.shape[:4], 2, -1),
        x, w, stride, lo, hi,
    )
    check(
        "transpose", lambda p: mx.transpose(p, (0, 4, 1, 2, 3)),
        x, w, stride, lo, hi,
    )
    check("slice", lambda p: p[:, 1:, 1:, 1:, 1:], x, w, stride, lo, hi)
    check("sum", lambda p: p.sum(axis=(1, 2, 3)), x, w, stride, lo, hi)
    check(
        "transpose after eval",
        evaled(lambda p: mx.transpose(p, (0, 4, 1, 2, 3))),
        x, w, stride, lo, hi,
    )
    check(
        "batch 0 only", lambda p: p[0], x, w, stride, lo, hi,
    )
    if o == int(np.prod(k)) * c:

        def chain(p, k=k, c=c):
            b, gd, gh, gw, _ = p.shape
            p = p.reshape(b, gd, gh, gw, *k, c)
            p = mx.transpose(p, (0, 1, 4, 2, 5, 3, 6, 7))
            return p.reshape(b, gd * k[0], gh * k[1], gw * k[2], c)

        check("reconstruct chain", chain, x, w, stride, lo, hi)
        check("chain then slice", lambda p: chain(p)[:, :, 1:, 1:], x, w, stride, lo, hi)
