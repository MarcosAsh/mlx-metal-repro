# Metal vs CPU stream for the depthwise conv paths, by padding.
import itertools
import mlx.core as mx
import numpy as np

mx.random.seed(0)


def err(f, *args, **kw):
    g = f(*args, **kw, stream=mx.gpu)
    c = f(*args, **kw, stream=mx.cpu)
    if g.shape != c.shape:
        return float("inf")
    return mx.abs(g - c).max().item()


print("conv1d groups=C forward, wrong cases / total by padding")
for lo, hi in ((0, 0), (0, 1), (0, 2), (0, 5), (1, 0), (1, 1), (1, 2), (2, 0)):
    bad = tot = 0
    for C, k, L, N in itertools.product((1, 4, 8, 16, 24), (1, 2, 3, 5), (8, 33), (1, 2)):
        if L + lo + hi < k:
            continue
        x = mx.random.normal((N, L, C))
        w = mx.random.normal((C, k, 1))
        e = err(mx.conv_general, x, w, padding=([lo], [hi]), groups=C)
        tot += 1
        bad += e > 1e-4
    print(f"  pad ({lo},{hi}): {bad}/{tot}")


def vjp_err(f, x, w):
    out = []
    cot = mx.random.normal(f(x, w, mx.cpu).shape)
    _, gg = mx.vjp(lambda a, b: f(a, b, mx.gpu), [x, w], [cot])
    _, gc = mx.vjp(lambda a, b: f(a, b, mx.cpu), [x, w], [cot])
    return [mx.abs(a - b).max().item() for a, b in zip(gg, gc)]


print("grads (dx err, dw err)")
for C, k in itertools.product((1, 4, 8), (2, 3)):
    x = mx.random.normal((2, 8, C))
    w = mx.random.normal((C, k, 1))
    for hi in range(k - 1):
        f = lambda a, b, s: mx.conv_general(
            a, b, padding=([k - 1], [hi]), flip=True, groups=C, stream=s
        )
        print(f"  flipped conv_general C={C} k={k} pad=({k-1},{hi})", vjp_err(f, x, w))
    for p in range(k):
        for op in (0,):
            wt = mx.random.normal((C, k, 1))
            f = lambda a, b, s: mx.conv_transpose1d(a, b, padding=p, groups=C, stream=s)
            print(f"  conv_transpose1d C={C} k={k} padding={p}", vjp_err(f, x, wt))
    f = lambda a, b, s: mx.conv1d(a, b, padding=0, groups=C, stream=s)
    print(f"  conv_general fwd pad (0,1) grads C={C} k={k}",
          vjp_err(lambda a, b, s: mx.conv_general(a, b, padding=([0], [1]), groups=C, stream=s), x, w))

print("conv2d depthwise (C % 8 == 0) asymmetric padding, wrong / total")
bad = tot = 0
for C, k, (lo, hi), stride in itertools.product(
    (8, 16), (2, 3, 5), ((0, 1), (0, 2), (1, 2), (2, 0), (0, 3)), (1, 2)
):
    x = mx.random.normal((2, 9, 11, C))
    w = mx.random.normal((C, k, k, 1))
    e = err(mx.conv_general, x, w, stride=stride, padding=([lo, lo], [hi, hi]), groups=C)
    tot += 1
    bad += e > 1e-3
print(f"  {bad}/{tot}")
print("conv1d groups=C, C%8==0, pad (0,1) through 2D path when the 1D fast path is off: see above")
