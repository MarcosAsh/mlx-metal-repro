import mlx.core as mx

print(mx.__version__, mx.default_device())
cases = {
    "take axis=1": lambda: mx.take_along_axis(mx.zeros((3, 0)), mx.zeros((3, 2), mx.int32), axis=1),
    "take axis=None": lambda: mx.take_along_axis(mx.zeros((3, 0)), mx.zeros((2,), mx.int32), axis=None),
    "put axis=1": lambda: mx.put_along_axis(mx.zeros((3, 0)), mx.zeros((3, 2), mx.int32), mx.array(1.0), axis=1),
    "take (0,0)<-(1,2)": lambda: mx.take_along_axis(mx.zeros((0, 0)), mx.zeros((1, 2), mx.int32), axis=1),
    "put (0,0)<-(1,2)": lambda: mx.put_along_axis(mx.zeros((0, 0)), mx.zeros((1, 2), mx.int32), mx.array(1.0), axis=1),
}
for name, f in cases.items():
    try:
        out = f()
        mx.eval(out)
        print(f"{name}: returns {out.shape} {out.tolist()}", flush=True)
    except Exception as e:
        print(f"{name}: raises {type(e).__name__}: {e}", flush=True)
