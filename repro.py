# One repro per process: python repro.py NAME. Prints OK or BUG, a crash is a bug.
import sys

import mlx.core as mx
import numpy as np


def take_along_axis_empty_axis():
    try:
        out = mx.take_along_axis(mx.zeros((3, 0)), mx.zeros((3, 2), mx.int32), 1)
        mx.eval(out)
        return False, f"returned {out.tolist()}, numpy raises"
    except ValueError as e:
        return True, str(e)


def kron_empty():
    try:
        return True, str(mx.kron(mx.zeros((2, 0)), mx.zeros((3, 2))).shape)
    except ValueError as e:
        return False, str(e)


def norm_inf_empty():
    try:
        out = mx.linalg.norm(mx.zeros((3, 0)), float("inf"), axis=1)
        return out.tolist() == [0, 0, 0], str(out.tolist())
    except ValueError as e:
        return False, str(e)


def arange_float_drift():
    a = np.array(mx.arange(0.0, 102.5, 0.1))
    e = np.abs(a - np.arange(0.0, 102.5, 0.1, dtype=np.float32)).max()
    return e < 1e-5, f"max diff from numpy float32 {e:.3g}"


def bf16_transposed_matmul():
    a = mx.ones((2, 2), mx.bfloat16)
    b = mx.ones((2, 8), mx.bfloat16)
    out = a.T @ b
    mx.eval(out)
    return out.sum().item() == 32, "ran"


if __name__ == "__main__":
    name, dev = sys.argv[1], sys.argv[2]
    mx.set_default_device(getattr(mx, dev))
    ok, msg = globals()[name]()
    print(name, dev, "OK" if ok else "BUG", msg, flush=True)
