# Pure mlx repros for the upstream candidates. python cases.py CASE DEV
# Each case prints "RESULT BUG ..." or "RESULT OK ..." (or "RESULT INFO ...").
import sys

import mlx.core as mx
import numpy as np

CASES = {}


def case(*devs):
    def deco(f):
        CASES[f.__name__] = (f, devs)
        return f

    return deco


def res(bug, msg):
    print("RESULT", "BUG" if bug else "OK", msg, flush=True)


@case("cpu", "gpu")
def take_along_axis_empty_axis():
    # Gathering from a zero length axis, as quantile/sparsemax do after a sort.
    x = mx.zeros((3, 0))
    idx = mx.zeros((3, 2), dtype=mx.int32)
    try:
        out = mx.take_along_axis(x, idx, axis=1)
        mx.eval(out)
        res(True, f"no error, returned {np.array(out).tolist()} (numpy raises IndexError)")
    except Exception as e:
        res(False, f"raises {type(e).__name__}: {str(e)[:80]}")


@case("cpu", "gpu")
def argmax_0d_keepdims():
    out = []
    for f in (mx.argmax, mx.argmin):
        try:
            r = f(mx.array(3.0), keepdims=True)
            mx.eval(r)
            out.append(f"{f.__name__} ok shape={r.shape} val={r.item()}")
        except Exception as e:
            out.append(f"{f.__name__} raises {str(e)[:70]}")
    res(any("raises" in o for o in out), " | ".join(out))


@case("cpu", "gpu")
def empty_matmul_readback():
    # Each step in its own process from the runner would be cleaner, but a
    # segfault already shows up as a crash in the runner.
    msgs = []
    for name, f in [
        ("m0", lambda: mx.zeros((0, 4)) @ mx.ones((4, 3))),
        ("m0+1", lambda: mx.zeros((0, 4)) @ mx.ones((4, 3)) + 1),
        ("k0", lambda: mx.zeros((3, 0)) @ mx.ones((0, 2))),
    ]:
        r = f()
        mx.eval(r)
        a = np.array(r)
        msgs.append(f"{name} {a.shape} {a.ravel()[:2].tolist()}")
    res(False, " | ".join(msgs))


@case("cpu", "gpu")
def norm_empty_vjp():
    w = mx.arange(1, 8).astype(mx.float32)
    x = mx.zeros((0, 7))
    g1 = np.array(mx.grad(lambda w: mx.sum(mx.fast.rms_norm(x, w, 1e-3)))(w))
    g2 = np.array(mx.grad(lambda w: mx.sum(mx.fast.layer_norm(x, w, w, 1e-3)))(w))
    bad = bool(np.abs(g1).max() > 0 or np.abs(g2).max() > 0)
    res(bad, f"rms dw={g1.tolist()} layer dw={g2.tolist()} want zeros")


def _ref_attn(q, k, v, scale, mask=None):
    s = (q * scale) @ k.swapaxes(-1, -2)
    if mask is not None:
        s = mx.where(mask, s, -1e30)
    return mx.softmax(s, axis=-1, precise=True) @ v


@case("cpu", "gpu")
def sdpa_vjp_short_query():
    msgs, bad = [], False
    for ql in (1, 8, 9):
        q = mx.random.normal((1, 2, ql, 64), key=mx.random.key(0))
        k = mx.random.normal((1, 2, 64, 64), key=mx.random.key(1))
        v = mx.random.normal((1, 2, 64, 64), key=mx.random.key(2))
        sc = 64**-0.5
        try:
            g = mx.grad(lambda q: (mx.fast.scaled_dot_product_attention(q, k, v, scale=sc) ** 2).sum())(q)
            gr = mx.grad(lambda q: (_ref_attn(q, k, v, sc) ** 2).sum())(q)
            e = mx.abs(g - gr).max().item()
            bad |= e > 1e-3
            msgs.append(f"q_len={ql} err {e:.2e}")
        except Exception as ex:
            bad = True
            msgs.append(f"q_len={ql} raises {str(ex)[:60]}")
    res(bad, " | ".join(msgs))


@case("cpu", "gpu")
def sdpa_fully_masked_row():
    # The output for a query row with every key masked, by query length.
    msgs, rows = [], []
    for L in (8, 64, 300):
        q, k, v = (mx.random.normal((1, 1, L, 64), key=mx.random.key(i)) for i in range(3))
        mask = mx.ones((L, L), dtype=mx.bool_)
        mask[0, :] = False
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
        row = np.array(out[0, 0, 0])
        mean_v = np.array(v[0, 0]).mean(0)
        if np.isnan(row).any():
            kind = "nan"
        elif np.abs(row).max() < 1e-6:
            kind = "zeros"
        elif np.abs(row - mean_v).max() < 1e-3:
            kind = "mean(v)"
        else:
            kind = f"other (sum(v)/{np.median(np.array(v[0, 0]).sum(0) / row):.0f})"
        rows.append(kind)
        msgs.append(f"L={L} {kind}")
    res(len(set(rows)) > 1, " | ".join(msgs))


@case("cpu", "gpu")
def reversed_gather_vjp():
    x = mx.arange(10).astype(mx.float32)
    w = mx.arange(10).astype(mx.float32) + 1
    msgs, bad = [], False
    for name, f, want in [
        ("x[::-1]", lambda t: (t[::-1] * w).sum(), w[::-1]),
        ("x[::-2]", lambda t: (t[::-2] * w[:5]).sum(), None),
        ("take rev", lambda t: (mx.take(t, mx.arange(9, -1, -1)) * w).sum(), w[::-1]),
        ("x[8:2:-3]", lambda t: (t[8:2:-3] * w[:2]).sum(), None),
    ]:
        g = mx.grad(f)(x)
        with mx.stream(mx.cpu):
            gc = mx.grad(f)(x)
        if want is None:
            want = gc
        e = mx.abs(g - want).max().item()
        bad |= e > 0
        msgs.append(f"{name} err {e:g}")
    res(bad, " | ".join(msgs))


@case("cpu", "gpu")
def custom_function_zero_outputs():
    @mx.custom_function
    def f(x):
        return []

    @f.vjp
    def f_vjp(primals, cotangents, outputs):
        return [mx.zeros_like(primals[0])]

    x = mx.ones((3,))
    out = f(x)
    o, g = mx.vjp(f, [x], [])
    mx.eval(o, g)
    res(False, f"no crash, outputs={len(out)} vjp grads={[a.shape for a in g]}")


@case("cpu")
def bf16_cpu_transposed_matmul():
    msgs = []
    a = mx.ones((2, 2), mx.bfloat16)
    b = mx.ones((2, 8), mx.bfloat16)
    for name, f in [
        ("aT@b", lambda: a.T @ b),
        ("b.T@a", lambda: b.T @ a),
        ("vjp", lambda: mx.vjp(lambda a, b: a @ b, [a, b], [mx.ones((2, 8), mx.bfloat16)])[1][0]),
        ("conv2d vjp", lambda: mx.grad(lambda x: mx.conv2d(x, mx.ones((4, 3, 3, 4), mx.bfloat16)).astype(mx.float32).sum())(mx.ones((1, 8, 8, 4), mx.bfloat16))),
    ]:
        r = f()
        mx.eval(r)
        msgs.append(f"{name} ok")
    res(False, " | ".join(msgs))


@case("cpu", "gpu")
def astype_float_to_int_vjp():
    x = mx.array([1.5, 2.5, 3.5])
    g = mx.grad(lambda t: (t.astype(mx.int32).astype(mx.float32) * t).sum())(x)
    msg = f"cast grad {np.array(g).tolist()} want [1,2,3]"
    bad = not np.allclose(np.array(g), [1, 2, 3])
    v = mx.arange(5).astype(mx.float32)
    try:
        g2 = mx.grad(lambda c: (mx.take(v, c.astype(mx.int32)) * c).sum())(mx.array([0.5, 2.5]))
        msg += f" | take grad {np.array(g2).tolist()} want [0,2]"
        bad |= not np.allclose(np.array(g2), [0, 2])
    except Exception as e:
        bad = True
        msg += f" | take grad raises {str(e)[:60]}"
    res(bad, msg)


@case("cpu", "gpu")
def as_strided_vmap():
    a = mx.arange(16).astype(mx.float32).reshape(2, 8)
    try:
        r = mx.vmap(lambda t: mx.as_strided(t, (3, 2), (2, 1)))(a)
        mx.eval(r)
        ok = np.allclose(np.array(r[1]), np.array(mx.as_strided(a[1], (3, 2), (2, 1))))
        res(not ok, f"vmap ok, matches per row: {ok}")
    except Exception as e:
        res(True, f"vmap raises {str(e)[:80]}")


@case("cpu", "gpu")
def as_strided_strided_view():
    v = mx.arange(40.0).reshape(2, 20)[:, ::2]
    try:
        r = mx.as_strided(v, (2, 4, 3), (10, 2, 1))
        res(False, f"ok {np.array(r[0, 1]).tolist()}")
    except Exception as e:
        res(True, f"raises {str(e)[:80]}")


@case("cpu", "gpu")
def searchsorted_vmap_sorted():
    s = mx.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    vals = mx.array([[2.5], [25.0]])
    try:
        r = mx.vmap(lambda a, b: mx.searchsorted(a, b))(s, vals)
        res(np.array(r).ravel().tolist() != [2, 2], f"vmap over sorted ok {np.array(r).tolist()} dtype {r.dtype}")
    except Exception as e:
        res(True, f"vmap over sorted raises {str(e)[:80]}")


@case("cpu")
def linalg_lu_det_grads():
    a = mx.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    msgs, bad = [], False
    for name, f in [
        ("lu_factor", lambda m: mx.linalg.lu_factor(m)[0].sum()),
        ("det", lambda m: mx.linalg.det(m)),
        ("slogdet", lambda m: mx.linalg.slogdet(m)[1]),
    ]:
        try:
            g = mx.grad(f)(a)
            mx.eval(g)
            msgs.append(f"{name} ok")
        except Exception as e:
            bad = True
            msgs.append(f"{name} raises {str(e)[:50]}")
    res(bad, " | ".join(msgs))


@case("cpu", "gpu")
def vmap_slice_update_vjp():
    mx.random.seed(0)

    def per(x, u, ct):
        f = lambda a, b: mx.slice_update(a, b, mx.array([1, 1]), axes=(0, 1))
        return mx.vjp(f, [x, u], [ct])[1]

    xs = mx.random.normal((3, 3, 4))
    us = mx.random.normal((3, 2, 2))
    cts = mx.random.normal((3, 3, 4))
    gx_v, gu_v = mx.vmap(per)(xs, us, cts)
    ok = []
    for i in range(3):
        gx, gu = per(xs[i], us[i], cts[i])
        ok.append(bool(mx.allclose(gx, gx_v[i])) and bool(mx.allclose(gu, gu_v[i])))
    res(not all(ok), f"per batch match {ok}")


@case("cpu", "gpu")
def tanh_second_derivative():
    d2 = mx.grad(lambda t: mx.grad(lambda u: mx.tanh(u).sum())(t).sum())
    r = np.array(d2(mx.array([-100.0, -30.0, 0.0, 30.0, 100.0])))
    res(bool(np.isnan(r).any()), f"tanh'' {r.tolist()} want finite, 0 at large |x|")


@case("cpu", "gpu")
def numpy_lhs_operand_grad():
    # numpy array on the left of a traced mlx array leaves the graph.
    a = np.array([1.0, 2.0, 3.0], np.float32)
    y = mx.array([2.0, 4.0, 6.0])
    r = type(a * y).__name__
    try:
        g = mx.grad(lambda t: mx.sum(mx.array(a * t)))(y)
        msg = f"np*mx grad {np.array(g).tolist()} want {a.tolist()}"
        bad = not np.allclose(np.array(g), a)
    except Exception as e:
        msg, bad = f"grad of np*mx raises {str(e)[:60]}", True
    res(bad, f"{msg}, np*mx returns {r}")


class _Wrap:
    def __init__(self, a):
        self.a = a

    def __mlx_array__(self):
        return self.a

    def __float__(self):
        return float(self.a.item())

    def __complex__(self):
        return complex(self.a.item())


@case("cpu")
def mlx_array_protocol():
    msgs, bad = [], False
    x = mx.array([1.0, 2.0])
    # binary op with an __mlx_array__ object
    try:
        r = x * _Wrap(mx.array([3.0, 4.0]))
        msgs.append(f"x*W(vec) {r.dtype} {np.array(r).tolist()}")
    except Exception as e:
        bad = True
        msgs.append(f"x*W(vec) raises {type(e).__name__} {str(e)[:50]}")
    # scalar wrapper, complex caster order
    try:
        r = x * _Wrap(mx.array(3.0))
        bad |= r.dtype != mx.float32
        msgs.append(f"x*W(scalar) dtype {r.dtype}")
    except Exception as e:
        bad = True
        msgs.append(f"x*W(scalar) raises {str(e)[:50]}")
    # grad through a scalar wrapper
    try:
        g = mx.grad(lambda t: (x * _Wrap(t)).sum())(mx.array(3.0))
        bad |= abs(g.item() - 3.0) > 1e-6
        msgs.append(f"grad via W(scalar) {g.item()} want 3")
    except Exception as e:
        bad = True
        msgs.append(f"grad via W(scalar) raises {str(e)[:50]}")
    # list of wrappers
    try:
        r = mx.array([_Wrap(mx.array(1.0)), _Wrap(mx.array(2.0))])
        msgs.append(f"array([W,W]) {np.array(r).tolist()}")
    except Exception as e:
        bad = True
        msgs.append(f"array([W,W]) raises {str(e)[:50]}")
    res(bad, " | ".join(msgs))


@case("cpu", "gpu")
def checkpoint_int_input():
    f = mx.checkpoint(lambda x, i: (x * i.astype(mx.float32)).sum())
    try:
        g = mx.grad(f)(mx.array([1.0, 2.0]), mx.array([3, 4]))
        res(not np.allclose(np.array(g), [3, 4]), f"grad {np.array(g).tolist()} want [3,4]")
    except Exception as e:
        res(True, f"raises {str(e)[:80]}")


@case("gpu")
def failed_cpu_linalg_poisons_next_eval():
    with mx.stream(mx.cpu):
        bad = mx.linalg.inv(mx.zeros((3, 3)))
    y = bad + 1
    try:
        mx.eval(y)
        first = "first eval no error"
    except Exception:
        first = "first eval raises"
    z = mx.exp(mx.array([1.0, 2.0]))
    try:
        mx.eval(z)
        res(False, f"{first}, unrelated eval ok")
    except Exception as e:
        res(True, f"{first}, unrelated eval RAISES {str(e)[:60]}")


@case("cpu", "gpu")
def fast_cross_entropy_second_derivative():
    logits = mx.array(np.random.default_rng(0).standard_normal((3, 5)).astype(np.float32))
    t = mx.array([0, 4, 2])
    loss = lambda z: mx.fast.cross_entropy(z, t).sum()
    try:
        h = mx.grad(lambda z: mx.grad(loss)(z).sum())(logits)
        mx.eval(h)
        res(False, "hvp ok")
    except Exception as e:
        res(True, f"hvp raises {str(e)[:80]}")


@case("cpu", "gpu")
def arange_float_drift():
    a = np.array(mx.arange(0.0, 102.5, 0.1))
    ref = np.arange(1025, dtype=np.float64) * 0.1
    e = np.abs(a - ref).max()
    en = np.abs(np.arange(0, 102.5, 0.1, dtype=np.float32) - ref).max()
    res(e > 10 * en, f"max err {e:.3g} at {int(np.abs(a - ref).argmax())}, numpy float32 {en:.3g}")


@case("gpu")
def reshape_flags_conv3d():
    mx.random.seed(0)
    x = mx.random.normal((2, 12, 15, 18, 2))
    w = mx.random.normal((240, 4, 5, 6, 2))
    y = mx.conv_general(x, w, stride=(4, 5, 6))
    out = np.array(y.reshape(-1, 240).T.reshape(-1))
    exp = np.array(y).reshape(-1, 240).T.reshape(-1)
    res(not np.allclose(out, exp), f"max diff {np.abs(out - exp).max():.3g}")


@case("gpu")
def depthwise_conv1d_end_padding():
    mx.random.seed(0)
    bad = tot = 0
    for C in (1, 4, 8):
        for k in (2, 4):
            x = mx.random.normal((2, 33, C))
            w = mx.random.normal((C, k, 1))
            g = mx.conv_general(x, w, padding=([0], [k - 1]), groups=C, stream=mx.gpu)
            c = mx.conv_general(x, w, padding=([0], [k - 1]), groups=C, stream=mx.cpu)
            tot += 1
            bad += mx.abs(g - c).max().item() > 1e-4
    res(bad > 0, f"{bad}/{tot} shapes differ from the CPU stream")


if __name__ == "__main__":
    name, dev = sys.argv[1], sys.argv[2]
    mx.set_default_device(mx.cpu if dev == "cpu" else mx.gpu)
    CASES[name][0]()
