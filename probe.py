# Tracer flag probe for fast Custom::vjp/jvp, run on Metal
import mlx.core as mx

print(mx.default_device())
mx.random.seed(0)
x = mx.random.normal((2, 8))
v = mx.random.normal((2, 8))
w0 = mx.ones((8,))
xc = mx.random.normal((3, 5))
vc = mx.random.normal((3, 5))


def run(name, fn):
    for do_eval in (False, True):
        try:
            g = mx.grad(lambda w0: fn(w0, do_eval))(w0)
            print(f"{name} eval={do_eval}: grad sum {g.sum().item():.4f}")
        except Exception as e:
            print(f"{name} eval={do_eval}: {type(e).__name__}: {e}")


# Codex's case: closure capture of an outer tracer, any op
def codex_rms(w0, do_eval):
    w = 2 * w0
    t = mx.jvp(lambda x: mx.fast.rms_norm(x, w, 1e-5), [x], [v])[1][0]
    if do_eval:
        mx.eval(w)
    return t.sum()


def codex_plain(w0, do_eval):
    w = 2 * w0
    t = mx.jvp(lambda x: x * w, [x], [v])[1][0]
    if do_eval:
        mx.eval(w)
    return t.sum()


# The unselected Custom input reaches the outer graph only through a jvp
# primal, so only Custom::jvp walks past it. Expected grad sum 64.
def boundary_rms(w0, do_eval):
    w = 2 * w0

    def inner(x, w):
        return mx.fast.rms_norm(x, mx.stop_gradient(w), 1e-5)

    t = mx.jvp(inner, [x, w], [v, mx.zeros_like(w)])[1][0]
    if do_eval:
        mx.eval(w)
    return t.sum() + (w * w).sum()


def boundary_ce(w0, do_eval):
    w = 2 * w0

    def inner(x, w):
        y = mx.argmax(mx.stop_gradient(w)[:5].reshape(1, 5), axis=-1)
        y = mx.broadcast_to(y, (3,))
        return mx.fast.cross_entropy(x, y)

    t = mx.jvp(inner, [xc, w], [vc, mx.zeros_like(w)])[1][0]
    if do_eval:
        mx.eval(w)
    return t.sum() + (w * w).sum()


for name, fn in [
    ("codex_rms", codex_rms),
    ("codex_plain", codex_plain),
    ("boundary_rms", boundary_rms),
    ("boundary_ce", boundary_ce),
]:
    run(name, fn)

# hvp and jvp of cross_entropy against the composed reference
y = mx.array([0, 4, 2])


def ref(x, y):
    s = mx.take_along_axis(x, mx.expand_dims(y, -1), -1).squeeze(-1)
    return mx.logsumexp(x, axis=-1) - s


def hvp(f):
    return mx.grad(lambda x: (mx.grad(lambda x: f(x, y).sum())(x) * vc).sum())


for name, f in [("hvp", lambda g: hvp(g)(xc)),
                ("jvp", lambda g: mx.jvp(lambda x: g(x, y), [xc], [vc])[1][0])]:
    try:
        a, b = f(ref), f(mx.fast.cross_entropy)
        print(name, "max err", mx.abs(a - b).max().item())
    except Exception as e:
        print(name, type(e).__name__, e)
