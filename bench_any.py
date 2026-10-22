# Time any and all on Metal across reduce paths for bool, int8 and uint8.
import time
import mlx.core as mx

def bench(f, x, iters=200):
    for _ in range(10):
        mx.eval(f(x))
    tic = time.perf_counter()
    for _ in range(iters):
        mx.eval(f(x))
    return (time.perf_counter() - tic) / iters * 1e6

print("mlx", mx.__version__, mx.default_device())
cases = [
    ("all-reduce 64M", (2**26,), None),
    ("row 4096x4096", (4096, 4096), 1),
    ("row small 2**20x8", (2**20, 8), 1),
    ("col 4096x4096", (4096, 4096), 0),
]
for name, shape, axis in cases:
    for dtype in [mx.bool_, mx.int8, mx.uint8]:
        x = mx.zeros(shape, dtype=dtype)
        mx.eval(x)
        for op in [mx.any, mx.all]:
            us = bench(lambda a: op(a, axis=axis), x)
            print(f"{name:20s} {str(dtype):16s} {op.__name__:4s} {us:9.1f} us")
