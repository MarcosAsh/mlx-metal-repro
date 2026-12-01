# VJP of short queries and sinks on Metal, per case
import mlx.core as mx

print(mx.default_device(), mx.device_info().get("architecture"))
mx.random.seed(0)


def ref_attn(q, k, v, scale, mask, sinks):
    s = (q * scale) @ mx.swapaxes(k, -1, -2)
    qL, kL = s.shape[-2:]
    if mask == "causal":
        keep = (mx.arange(qL)[:, None] + kL - qL) >= mx.arange(kL)[None]
        s = mx.where(keep, s, mx.finfo(s.dtype).min)
    if sinks is not None:
        sk = mx.broadcast_to(sinks.reshape(1, -1, 1, 1), (*s.shape[:-1], 1))
        s = mx.concatenate([sk.astype(s.dtype), s], axis=-1)
    p = mx.softmax(s.astype(mx.float32), axis=-1).astype(s.dtype)
    if sinks is not None:
        p = p[..., 1:]
    return p @ v


fails = 0
for dtype in (mx.float32, mx.float16):
    tol = 1e-3 if dtype == mx.float32 else 2e-2
    for D in (64, 128):
        for qL in (1, 4, 8, 9, 16, 128):
            kL = 128
            q = mx.random.normal((1, 4, qL, D)).astype(dtype)
            k = mx.random.normal((1, 4, kL, D)).astype(dtype)
            v = mx.random.normal((1, 4, kL, D)).astype(dtype)
            sinks = mx.random.normal((4,)).astype(dtype)
            cot = mx.random.normal((1, 4, qL, D)).astype(dtype)
            for mask in (None, "causal"):
                for s in (None, sinks):
                    tag = f"{dtype} D={D} qL={qL} mask={mask} sinks={s is not None}"

                    def fast(q, k, v):
                        return mx.fast.scaled_dot_product_attention(
                            q, k, v, scale=D**-0.5, mask=mask, sinks=s
                        )

                    def ref(q, k, v):
                        return ref_attn(q, k, v, D**-0.5, mask, s)

                    try:
                        outs, grads = mx.vjp(fast, [q, k, v], [cot])
                        routs, rgrads = mx.vjp(ref, [q, k, v], [cot])
                        errs = [
                            mx.abs(a - b).max().item()
                            for a, b in zip(outs + grads, routs + rgrads)
                        ]
                        ok = max(errs) <= tol * 10
                        fails += not ok
                        e = " ".join(f"{x:.2g}" for x in errs)
                        print(f"{'ok  ' if ok else 'FAIL'} {tag}: out/dq/dk/dv err {e}")
                    except Exception as e:
                        fails += 1
                        print(f"FAIL {tag}: {type(e).__name__}: {e}")
print(f"probe failures: {fails}")
