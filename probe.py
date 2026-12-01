# Fully masked rows on the full attention kernel (qL > 8)
import mlx.core as mx

print(mx.default_device(), mx.device_info().get("architecture"))
mx.random.seed(0)


def ref_attn(q, k, v, scale, keep):
    q, k, v = (x.astype(mx.float32) for x in (q, k, v))
    s = (q * scale) @ mx.swapaxes(k, -1, -2)
    s = mx.where(keep, s, -mx.inf)
    p = mx.softmax(s, axis=-1)
    p = mx.where(mx.isnan(p), 0, p)
    return p @ v


def stats(a):
    a = a.astype(mx.float32)
    nan = mx.isnan(a).sum().item()
    inf = mx.isinf(a).sum().item()
    zero = mx.all(a == 0).item()
    return f"nan={nan} inf={inf} zero={zero}"


qL = 16
fails = 0
for dtype in (mx.float32, mx.float16, mx.bfloat16):
    tol = {mx.float32: 1e-4, mx.float16: 5e-3, mx.bfloat16: 2e-2}[dtype]
    for D in (64, 128):
        for kL in (8, 20, 32, 100, 1024):
            q = mx.random.normal((1, 2, qL, D)).astype(dtype)
            k = mx.random.normal((1, 2, kL, D)).astype(dtype)
            v = mx.random.normal((1, 2, kL, D)).astype(dtype)
            keep = mx.ones((qL, kL), dtype=mx.bool_)
            keep[1] = False
            # Row 2 sees only keys after the first block
            if kL > 32:
                keep[2, :32] = False
            # Row 3 sees only its first key
            keep[3, 1:] = False
            ref = ref_attn(q, k, v, D**-0.5, keep)
            for mname, mask in (
                ("bool", keep),
                ("add", mx.where(keep, 0.0, -mx.inf).astype(dtype)),
            ):
                tag = f"{dtype} D={D} kL={kL} {mname}"
                try:
                    out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=D**-0.5, mask=mask
                    )
                    row1_zero = mx.all(out[..., 1, :] == 0).item()
                    err = mx.abs(out.astype(mx.float32) - ref).max().item()
                    ok = row1_zero and err <= tol
                    fails += not ok
                    print(f"{'ok  ' if ok else 'FAIL'} {tag}: row1 zero={row1_zero} maxerr={err:.3g}")
                except Exception as e:
                    fails += 1
                    print(f"FAIL {tag}: {type(e).__name__}: {e}")

# No keys
for D in (64, 128):
    q = mx.random.normal((1, 2, qL, D))
    k = mx.zeros((1, 2, 0, D))
    out = mx.fast.scaled_dot_product_attention(q, k, k, scale=D**-0.5)
    print(f"kL=0 qL={qL} D={D}: {stats(out)}")

# Huge values: rows 0 (no mask), 1 (fully masked), 2 (one key visible)
print("huge V")
for dtype in (mx.float32, mx.bfloat16, mx.float16):
    big = 60000.0 if dtype == mx.float16 else 2.0**126
    for kL in (8, 32, 100):
        q = mx.random.normal((1, 1, qL, 64)).astype(dtype)
        k = mx.random.normal((1, 1, kL, 64)).astype(dtype)
        v = mx.full((1, 1, kL, 64), big, dtype=dtype)
        keep = mx.ones((qL, kL), dtype=mx.bool_)
        keep[1] = False
        keep[2, 1:] = False
        for mname, mask in (
            ("bool", keep),
            ("add", mx.where(keep, 0.0, -mx.inf).astype(dtype)),
        ):
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=0.125, mask=mask
            )
            rows = " | ".join(f"row{i} {stats(out[0, 0, i])}" for i in range(3))
            print(f"{dtype} kL={kL} {mname}: {rows}")

print(f"probe failures: {fails}")
