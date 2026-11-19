import mlx.core as mx
import numpy as np

x = mx.random.normal((2, 12, 15, 18, 2), key=mx.random.key(0))
w = mx.random.normal((240, 4, 5, 6, 2), key=mx.random.key(1))


def f(x, w):
    y = mx.conv_general(x, w, stride=[4, 5, 6])
    return y.view(mx.float16).reshape(-1, 480).T.reshape(-1)


gpu = np.array(f(x, w).view(mx.uint16))
with mx.stream(mx.cpu):
    cpu = np.array(f(x, w).view(mx.uint16))
print(mx.__version__, "view mismatches:", int((gpu != cpu).sum()))
