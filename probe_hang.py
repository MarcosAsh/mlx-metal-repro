# Cross stream graphs that must finish: a CPU result feeds the GPU, the GPU
# feeds the CPU and the CPU feeds the GPU again, in one eval and with async_eval.
import sys
import threading

import mlx.core as mx


def run():
    for i in range(50):
        a = mx.add(mx.ones((64,), stream=mx.cpu), 1.0, stream=mx.cpu)
        b = mx.multiply(a, 2.0, stream=mx.gpu)
        c = mx.add(b, 1.0, stream=mx.cpu)
        d = mx.multiply(c, 3.0, stream=mx.gpu)
        s2 = mx.new_stream(mx.gpu) if i == 0 else s2
        e = mx.add(d, b, stream=s2)
        f = mx.add(e, a, stream=mx.cpu)
        if i % 2:
            mx.eval(f)
        else:
            mx.async_eval(f)
        assert f.sum().item() == 64 * (((2 * 2 + 1) * 3 + 4) + 2), f.sum().item()
    # A failing CPU op in the middle of such a chain
    x = mx.linalg.inv(mx.zeros((3, 3)), stream=mx.cpu)
    y = mx.add(mx.multiply(x, 2.0, stream=mx.gpu), 1.0, stream=mx.cpu)
    z = mx.add(y, 1.0, stream=mx.gpu)
    try:
        mx.eval(z)
        print("chain error: not raised")
    except RuntimeError as err:
        print("chain error: raised", str(err)[:50])
    for s in [mx.cpu, mx.gpu]:
        try:
            mx.synchronize(s)
        except RuntimeError:
            pass
    print("after:", mx.exp(mx.zeros((2,))).sum().item())


t = threading.Thread(target=run, daemon=True)
t.start()
t.join(120)
print("HANG" if t.is_alive() else "done", flush=True)
sys.exit(1 if t.is_alive() else 0)
