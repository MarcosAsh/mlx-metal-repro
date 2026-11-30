import mlx.core as mx
import numpy as np

tiny = np.float32(1.401298464324817e-45)
cases = {
    "argmax [-1,-0,denorm]": (mx.argmax, np.argmax, np.array([-1.0, -0.0, tiny], np.float32)),
    "argmin [0,minnormal,-denorm,0,..]": (mx.argmin, np.argmin, np.array([0.0, 1.1754943508222875e-38, -tiny, 0.0, 459367.0], np.float32)),
    "argmax [-0, 0]": (mx.argmax, np.argmax, np.array([-0.0, 0.0], np.float32)),
    "argmax [0, -0]": (mx.argmax, np.argmax, np.array([0.0, -0.0], np.float32)),
    "argmin [0, -0]": (mx.argmin, np.argmin, np.array([0.0, -0.0], np.float32)),
    "argmax [0, denorm]": (mx.argmax, np.argmax, np.array([0.0, tiny], np.float32)),
    "argmin [0, -denorm]": (mx.argmin, np.argmin, np.array([0.0, -tiny], np.float32)),
    "max [0, denorm]": (mx.max, np.max, np.array([0.0, tiny], np.float32)),
    "greater denorm>0": (lambda x: mx.greater(x[1], x[0]), lambda x: x[1] > x[0], np.array([0.0, tiny], np.float32)),
}
for name, (f, g, x) in cases.items():
    for dev in (mx.cpu, mx.gpu):
        try:
            r = f(mx.array(x), stream=dev) if f in (mx.argmax, mx.argmin, mx.max) else f(mx.array(x))
            r = np.array(r)
        except Exception as e:
            r = repr(e)
        print(f"{name:36s} {str(dev):16s} mlx={r!r} numpy={g(x)!r}")
# Big array with the denormal far in so the general multi-thread path runs
x = np.zeros(10000, np.float32); x[7777] = tiny
print("argmax big", np.array(mx.argmax(mx.array(x), stream=mx.gpu)), np.array(mx.argmax(mx.array(x), stream=mx.cpu)), np.argmax(x))
print("roundtrip denorm", np.array(mx.array(x) + 0)[7777], np.array(mx.abs(mx.array(x), stream=mx.gpu))[7777])
