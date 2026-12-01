# One timing pass of the full attention kernel, run once per variant per round
import sys
import time

import mlx.core as mx

variant = sys.argv[1]
B, H, L, D = 1, 16, 2048, 128
mx.random.seed(0)
for dtype, mask_kind in ((mx.float16, None), (mx.float16, "bool"), (mx.float32, None)):
    q = mx.random.normal((B, H, L, D)).astype(dtype)
    k = mx.random.normal((B, H, L, D)).astype(dtype)
    v = mx.random.normal((B, H, L, D)).astype(dtype)
    mask = None
    if mask_kind == "bool":
        mask = mx.random.uniform(shape=(L, L)) > 0.1
    mx.eval(q, k, v, mask)

    def f():
        return mx.fast.scaled_dot_product_attention(
            q, k, v, scale=D**-0.5, mask=mask
        )

    for _ in range(5):
        mx.eval(f())
    times = []
    for _ in range(7):
        tic = time.perf_counter()
        for _ in range(10):
            mx.eval(f())
        times.append((time.perf_counter() - tic) / 10 * 1e3)
    times.sort()
    name = f"{str(dtype).split('.')[-1]}{'+bool' if mask_kind else ''}"
    print(f"BENCH {variant} {name} median={times[3]:.3f} min={times[0]:.3f}")
