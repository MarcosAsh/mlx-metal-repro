# Eval latency: GPU only, CPU result feeding the GPU, and two GPU streams.
import time

import mlx.core as mx

mx.set_default_device(mx.gpu)
s2 = mx.new_stream(mx.gpu)
x = mx.ones((256,))
mx.eval(x)


def gpu_only():
    return mx.exp(x) + 1


def cpu_to_gpu():
    return mx.add(mx.multiply(x, 2.0, stream=mx.cpu), 1.0, stream=mx.gpu)


def gpu_to_gpu():
    return mx.add(mx.multiply(x, 2.0, stream=s2), 1.0, stream=mx.gpu)


for name, f in [("gpu_only", gpu_only), ("cpu_to_gpu", cpu_to_gpu), ("gpu_to_gpu", gpu_to_gpu)]:
    for _ in range(200):
        mx.eval(f())
    ts = []
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(1000):
            mx.eval(f())
        ts.append((time.perf_counter() - t0) / 1000 * 1e6)
    ts.sort()
    print(f"{name}: median {ts[3]:.1f} us/eval (min {ts[0]:.1f})", flush=True)
