# Empty K/V forward and VJP values on Metal
import mlx.core as mx

print(mx.default_device())
mx.random.seed(0)


def stats(a):
    return f"nan={mx.isnan(a).sum().item()} maxabs={mx.abs(a).max().item() if a.size else 0}"


for D in (64, 128):
    for qL in (1, 4, 8, 16):
        q = mx.random.normal((1, 2, qL, D))
        k = mx.zeros((1, 2, 0, D))
        v = mx.zeros((1, 2, 0, D))
        cot = mx.ones((1, 2, qL, D))

        def f(q, k, v):
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5)

        try:
            out = f(q, k, v)
            print(f"D={D} qL={qL} kL=0 inference: {stats(out)}")
        except Exception as e:
            print(f"D={D} qL={qL} kL=0 inference: {type(e).__name__}: {e}")
        try:
            outs, grads = mx.vjp(f, [q, k, v], [cot])
            print(f"D={D} qL={qL} kL=0 vjp out: {stats(outs[0])} dq: {stats(grads[0])}")
        except Exception as e:
            print(f"D={D} qL={qL} kL=0 vjp: {type(e).__name__}: {e}")
