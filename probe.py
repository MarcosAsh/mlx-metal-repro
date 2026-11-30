# Probe: fully masked row output and sdpa vjp with short queries.
import sys
import mlx.core as mx
import numpy as np

print("mlx", mx.__version__, mx.default_device(), mx.device_info().get("architecture", ""))

def kind(row, v):
    row = np.array(row.astype(mx.float32))
    if np.isnan(row).any():
        return "nan"
    if np.abs(row).max() == 0:
        return "zeros"
    s = np.array(v.astype(mx.float32)).sum(0)
    return f"sum/{np.median(s / row):.0f}"

bad = 0
for D in (64, 128):
    for dt in (mx.float32, mx.float16):
        for qL, kL in ((4, 64), (9, 9), (9, 20), (20, 32), (33, 33), (64, 100), (16, 1024)):
            q, k, v = (mx.random.normal((1, 2, L, D), key=mx.random.key(i)).astype(dt)
                       for i, L in enumerate((qL, kL, kL)))
            out = []
            for mt in ("bool", "-inf"):
                m = np.ones((qL, kL), dtype=bool)
                m[1] = False
                if mt == "bool":
                    mask = mx.array(m)
                else:
                    mask = mx.array(np.where(m, 0, -np.inf).astype(np.float32)).astype(dt)
                o = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask=mask)
                kd = kind(o[0, 0, 1], v[0, 0])
                bad += kd != "zeros"
                out.append(f"{mt}={kd}")
            print(f"D={D} {str(dt)[10:]:8s} qL={qL:3d} kL={kL:5d} " + " ".join(out))

def ref(q, k, v, sc, causal):
    s = (q * sc) @ k.swapaxes(-1, -2)
    if causal:
        qL, kL = s.shape[-2:]
        m = mx.arange(kL - qL, kL)[:, None] >= mx.arange(kL)[None]
        s = mx.where(m, s, -mx.inf)
    return mx.softmax(s, axis=-1, precise=True) @ v

for causal in (False, True):
    for ql in (1, 4, 8, 9):
        q = mx.random.normal((1, 2, ql, 64), key=mx.random.key(0))
        k = mx.random.normal((1, 2, 64, 64), key=mx.random.key(1))
        v = mx.random.normal((1, 2, 64, 64), key=mx.random.key(2))
        sc = 64**-0.5
        mask = "causal" if causal else None
        try:
            g = mx.grad(lambda q, k, v: (mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask=mask) ** 2).sum(), argnums=(0, 1, 2))(q, k, v)
            gr = mx.grad(lambda q, k, v: (ref(q, k, v, sc, causal) ** 2).sum(), argnums=(0, 1, 2))(q, k, v)
            e = max(mx.abs(a - b).max().item() for a, b in zip(g, gr))
            bad += e > 1e-3
            print(f"vjp causal={causal} qL={ql} err {e:.2e}")
        except Exception as ex:
            bad += 1
            print(f"vjp causal={causal} qL={ql} raises {str(ex)[:100]}")
print("BAD", bad)
