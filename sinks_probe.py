# Gradient wrt q only, with sinks, by query length and head dim.
import mlx.core as mx
for D in (64, 72):
    for qL in (1, 8, 16):
        q = mx.random.normal((1, 4, qL, D)); k = mx.random.normal((1, 4, 64, D)); v = mx.random.normal((1, 4, 64, D))
        sinks = mx.random.normal((4,))
        try:
            g = mx.grad(lambda q: mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, sinks=sinks).sum())(q)
            mx.eval(g); r = "ok"
        except Exception as e:
            r = "raises " + str(e)[:70]
        print(f"D={D} qL={qL} {r}")
