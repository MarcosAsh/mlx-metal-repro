# Which consumers of a failed CPU op raise the error. 20 runs each.
import mlx.core as mx


def bad():
    return mx.linalg.inv(mx.zeros((3, 3), stream=mx.cpu), stream=mx.cpu)


def later_buffer():
    # Wait and fence signal in one buffer, final signal in a later one
    y = mx.add(bad(), 1.0, stream=mx.gpu)
    z = mx.add(y, 1.0, stream=mx.cpu)
    for _ in range(200):
        z = mx.add(z, 1.0, stream=mx.gpu)
    return z


s2 = mx.new_stream(mx.cpu)
g2 = mx.new_stream(mx.gpu)


def gpu_then_cpu():
    return mx.add(mx.add(bad(), 1.0, stream=mx.gpu), 1.0, stream=s2)


def gpu_then_gpu():
    return mx.add(mx.add(bad(), 1.0, stream=mx.gpu), 1.0, stream=g2)


def cpu_to_gpu():
    return mx.add(bad(), 1.0, stream=mx.gpu)


def drain():
    for s in [mx.cpu, s2, mx.gpu, g2]:
        try:
            mx.synchronize(s)
        except RuntimeError:
            pass


for name, f in [
    ("cpu_to_gpu", cpu_to_gpu),
    ("later_buffer", later_buffer),
    ("gpu_then_cpu", gpu_then_cpu),
    ("gpu_then_gpu", gpu_then_gpu),
]:
    raised = stale = 0
    for _ in range(20):
        try:
            mx.eval(f())
        except RuntimeError:
            raised += 1
        try:
            mx.eval(mx.exp(mx.zeros((2,), stream=mx.gpu), stream=mx.gpu))
        except RuntimeError:
            stale += 1
        drain()
    print(f"{name}: eval raised {raised}/20, next GPU eval raised {stale}/20", flush=True)
