import sys

import mlx.core as mx
import numpy as np

print("mlx", mx.__version__)
rng = np.random.default_rng(0)
D = 64
print("qL kL dtype | gpu bool | cpu bool | gpu -inf | cpu -inf")
for dtype in (mx.float32, mx.float16):
    for qL, kL in [(1, 1), (1, 8), (8, 8), (9, 9), (16, 16), (20, 20), (32, 32),
                   (33, 33), (300, 300), (1024, 1024), (4, 1024), (16, 1024), (9, 300)]:
        q = mx.array(rng.standard_normal((1, 2, qL, D)), dtype=dtype)
        k = mx.array(rng.standard_normal((1, 2, kL, D)), dtype=dtype)
        v = mx.array(rng.standard_normal((1, 2, kL, D)), dtype=dtype)
        m = np.ones((qL, kL), dtype=bool)
        m[0, :] = False  # query row 0 masks every key
        bmask = mx.array(m)
        fmask = mx.where(bmask, 0.0, -float("inf")).astype(dtype)
        vs = np.array(v.astype(mx.float32))[0, 0]
        cols = []
        for mask in (bmask, fmask):
            for dev in (mx.gpu, mx.cpu):
                with mx.stream(dev):
                    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask=mask)
                row = np.array(o.astype(mx.float32))[0, 0, 0]
                if np.isnan(row).all():
                    desc = "nan"
                elif (row == 0).all():
                    desc = "zeros"
                else:
                    # Find N with row == sum(v) / N.
                    n = vs.sum(0) / np.where(row == 0, np.nan, row)
                    n = np.nanmedian(n)
                    desc = f"sum(v)/{n:.0f}" if np.allclose(row, vs.sum(0) / round(n), atol=1e-2) else "other"
                cols.append(desc)
        print(f"{qL:4d} {kL:4d} {str(dtype)[10:]:8s} | " + " | ".join(f"{c:12s}" for c in (cols[0], cols[1], cols[2], cols[3])))
