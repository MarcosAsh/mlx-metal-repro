# Higher order derivatives through mx.fast.cross_entropy on the default device.
import mlx.core as mx

mx.random.seed(0)
x = mx.random.normal((3, 5))
y = mx.array([0, 4, 2])
v = mx.random.normal((3, 5))


def ref(x, y):
    s = mx.take_along_axis(x, mx.expand_dims(y, -1), -1).squeeze(-1)
    return mx.logsumexp(x, axis=-1) - s


results = {}
for name, f in [("ref", ref), ("fast", mx.fast.cross_entropy)]:
    for what, g in [
        ("hvp", lambda: mx.grad(lambda x: (mx.grad(lambda x: f(x, y).sum())(x) * v).sum())(x)),
        ("jvp", lambda: mx.jvp(lambda x: f(x, y), [x], [v])[1][0]),
        ("jvp_of_grad", lambda: mx.jvp(mx.grad(lambda x: f(x, y).sum()), [x], [v])[1][0]),
        ("vmap_grad", lambda: mx.vmap(mx.grad(lambda x: f(x, y).sum()))(mx.stack([x, x]))),
        ("bf16_hvp", lambda: mx.grad(lambda x: (mx.grad(lambda x: f(x.astype(mx.bfloat16), y).sum())(x) * v).sum())(x)),
    ]:
        try:
            r = g()
            mx.eval(r)
            results[name, what] = r
            diff = ""
            if name == "fast" and ("ref", what) in results:
                d = mx.abs(r - results["ref", what]).max().item()
                diff = f" max diff vs ref {d:.2e}"
            print(f"{name} {what}: ok{diff}", flush=True)
        except Exception as e:
            print(f"{name} {what}: RAISES {str(e)[:80]}", flush=True)

# Other fast ops through the changed Custom::vjp and jvp
w = mx.random.normal((5,))
b = mx.random.normal((5,))
for name, f in [
    ("rms_norm", lambda x: mx.fast.rms_norm(x, w, 1e-5)),
    ("layer_norm", lambda x: mx.fast.layer_norm(x, w, b, 1e-5)),
]:
    try:
        h = mx.grad(lambda x: (mx.grad(lambda x: (f(x) ** 2).sum())(x) * v).sum())(x)
        t = mx.jvp(f, [x], [v])[1][0]
        mx.eval(h, t)
        print(f"{name}: hvp sum={h.sum().item():.6f} jvp sum={t.sum().item():.6f}")
    except Exception as e:
        print(f"{name}: RAISES {str(e)[:80]}")
