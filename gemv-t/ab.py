# Time one row times W [K, N] (the gemv_t path) for a grid of shapes with
# whatever mlx is installed. ab.sh runs it under the stock and patched wheels
# in turns and compare.py takes the medians.
import json, os, sys, time
import mlx.core as mx

WEIGHT_MB = int(os.environ.get("WEIGHT_MB", 128))
REPS = int(os.environ.get("REPS", 3))

KS = (64, 256, 1024, 2048, 4096, 8192, 16384)
NS = (4, 32, 100, 256, 512, 768, 1024, 1536, 2047)
SHAPES = [(k, n, "bfloat16") for k in KS for n in NS]
# Wide N the patch only changes for K >= 8192, plus unchanged controls
SHAPES += [(k, n, "bfloat16") for k in (4096, 8192, 14336, 16384) for n in (2048, 3072, 4096)]
SHAPES += [(2048, 128256, "bfloat16")]
SHAPES += [(k, n, d) for d in ("float32", "float16") for k, n in ((2048, 512), (4096, 256), (8192, 2048), (777, 1500))]


def fix(y, K):
    n = y.shape[-1]
    return y[..., :K] if n >= K else mx.tile(y, (1, -(-K // n)))[..., :K]


def best(fn, n):
    mx.eval(fn())
    b = 1e9
    for _ in range(REPS):
        t = time.perf_counter()
        mx.eval(fn())
        b = min(b, (time.perf_counter() - t) / n)
    return b


out = {}
for K, N, dt in SHAPES:
    dtype = getattr(mx, dt)
    copies = max(2, min(256, int(WEIGHT_MB * 2**20 // (K * N * dtype.size))))
    ws = [(mx.random.normal((K, N)) * 0.02).astype(dtype) for _ in range(copies)]
    x0 = mx.random.normal((1, K)).astype(dtype)
    mx.eval(ws, x0)

    def chained():
        x = x0
        for w in ws:
            x = fix(x @ w, K)
        return x

    out[f"{K},{N},{dt}"] = (best(chained, copies), best(lambda: [x0 @ w for w in ws], copies))
    del ws
    mx.clear_cache()
json.dump({"mlx": mx.__version__, "t": out}, open(sys.argv[1], "w"))
