# Fully masked rows on the full Steel kernel: normal and huge values
import mlx.core as mx

print(mx.default_device(), mx.device_info().get("architecture"))
mx.random.seed(0)


def row_stats(a):
    a = a.astype(mx.float32)
    return (
        f"nan={mx.isnan(a).sum().item()} inf={mx.isinf(a).sum().item()} "
        f"maxabs={mx.abs(mx.where(mx.isnan(a), 0, a)).max().item():.3g} "
        f"zero={mx.all(a == 0).item()}"
    )


qL = 16
for dtype in (mx.float32, mx.float16, mx.bfloat16):
    for D in (64, 128, 256):
        for kL in (32, 100, 1024):
            q = mx.random.normal((1, 1, qL, D)).astype(dtype)
            k = mx.random.normal((1, 1, kL, D)).astype(dtype)
            v = mx.random.normal((1, 1, kL, D)).astype(dtype)
            keep = mx.ones((qL, kL), dtype=mx.bool_)
            keep[1] = False
            # Row 2 sees only the keys past the first block of 32
            keep[2, :32] = False
            if kL <= 32:
                keep[2] = True
            tag = f"{dtype} D={D} kL={kL}"
            for big in (False, True):
                vv = v
                if big:
                    if dtype == mx.float16:
                        vv = mx.full(v.shape, 60000.0, dtype=dtype)
                    else:
                        vv = mx.full(v.shape, 2.0**126, dtype=dtype)
                for mname, mask in (
                    ("bool", keep),
                    ("add", mx.where(keep, 0.0, -mx.inf).astype(dtype)),
                ):
                    try:
                        out = mx.fast.scaled_dot_product_attention(
                            q, k, vv, scale=D**-0.5, mask=mask
                        )
                        mx.eval(out)
                        r1 = row_stats(out[0, 0, 1])
                        r2 = row_stats(out[0, 0, 2])
                        print(f"{tag} big={big} {mname}: row1 {r1} | row2 {r2}")
                    except Exception as e:
                        print(f"{tag} big={big} {mname}: {type(e).__name__}: {e}")

# Rough timing, main vs fix on the same runner class
import time

for dtype, mask_kind in ((mx.float16, None), (mx.float16, "bool"), (mx.float32, None)):
    B, H, L, D = 1, 16, 2048, 128
    q = mx.random.normal((B, H, L, D)).astype(dtype)
    k = mx.random.normal((B, H, L, D)).astype(dtype)
    v = mx.random.normal((B, H, L, D)).astype(dtype)
    mask = None
    if mask_kind == "bool":
        mask = mx.random.uniform(shape=(L, L)) > 0.1
    f = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask=mask)
    for _ in range(5):
        mx.eval(f())
    times = []
    for _ in range(5):
        tic = time.perf_counter()
        for _ in range(20):
            mx.eval(f())
        times.append((time.perf_counter() - tic) / 20 * 1e3)
    print(f"bench {dtype} mask={mask_kind}: min {min(times):.3f} ms median {sorted(times)[2]:.3f} ms")
