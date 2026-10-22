# Probe any/all on 1 byte ints across Metal reduce paths, compare to numpy.
import sys
import numpy as np
import mlx.core as mx

dev = sys.argv[1] if len(sys.argv) > 1 else "gpu"
mx.set_default_device(mx.gpu if dev == "gpu" else mx.cpu)
print("mlx", mx.__version__, "device", mx.default_device())

rng = np.random.default_rng(0)
cases = [
    ((2,), None),
    ((70,), None),
    ((10000,), None),
    ((300000,), None),
    ((1, 4), 1),
    ((4, 33), 1),
    ((16, 1000), 1),
    ((8, 5000), 1),
    ((2, 70000), 1),
    ((3, 7, 9), (1, 2)),
    ((4, 6, 5, 7), (1, 3)),
    ((33, 4), 0),
    ((5000, 8), 0),
    ((8, 300, 4), 1),
    ((64, 64, 3), (0, 1)),
    ((40, 3, 50), (0, 2)),
]
bad = 0
total = 0
for dtype in ["int8", "uint8"]:
    for shape, axis in cases:
        for transpose in [False, True]:
            for op in ["any", "all"]:
                if op == "any":
                    # Mostly zero, a few even nonzero values
                    x = np.zeros(shape, dtype=dtype)
                    flat = x.reshape(-1)
                    idx = rng.choice(flat.size, max(1, flat.size // 7), replace=False)
                    flat[idx] = 2 * rng.integers(1, 60, size=idx.size)
                else:
                    # All nonzero and even
                    x = (2 * rng.integers(1, 60, size=shape)).astype(dtype)
                if transpose and x.ndim > 1:
                    xn = np.swapaxes(x, 0, -1)
                else:
                    xn = x
                xm = mx.array(x)
                if transpose and x.ndim > 1:
                    xm = mx.swapaxes(xm, 0, -1)
                ref = getattr(np, op)(xn, axis=axis)
                out = np.array(getattr(mx, op)(xm, axis=axis))
                total += 1
                if not np.array_equal(ref, out):
                    bad += 1
                    print(f"MISMATCH {op} {dtype} shape={xn.shape} axis={axis} T={transpose}: "
                          f"{int((ref != out).sum())}/{np.size(ref)} wrong")
# Low bit check and odd values sanity
for dtype in [mx.int8, mx.uint8]:
    print(dtype, "any([0,2])", mx.any(mx.array([0, 2], dtype=dtype)).item(),
          "any([0,3])", mx.any(mx.array([0, 3], dtype=dtype)).item(),
          "all([2,2])", mx.all(mx.array([2, 2], dtype=dtype)).item(),
          "any([[4,4,2,6]],1)", mx.any(mx.array([[4, 4, 2, 6]], dtype=dtype), axis=1).tolist())
print(f"{bad}/{total} mismatches")
