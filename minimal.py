import mlx.core as mx
import numpy as np

x = mx.random.normal((2, 12, 15, 18, 2), key=mx.random.key(0))
w = mx.random.normal((240, 4, 5, 6, 2), key=mx.random.key(1))


def f(x, w):
    y = mx.conv_general(x, w, stride=[4, 5, 6])
    return y.reshape(-1, 240).T.reshape(-1)


gpu = f(x, w)
with mx.stream(mx.cpu):
    cpu = f(x, w)
print(mx.__version__, "max abs diff:", np.abs(np.array(gpu) - np.array(cpu)).max())
