"""Metal vs CPU for the extract_patches_3d -> reconstruct round trip.

Mirrors keras image.extract_patches_3d / reconstruct_patches on mlx, with
the failing test_reconstruct_patches_3d case, and checks each stage.
"""

import itertools
import sys

import mlx.core as mx
import numpy as np

print("mlx", mx.__version__, "metal", mx.metal.is_available(), flush=True)

CASES = [
    # (d, h, w, c), size, padding lo, padding hi
    ((11, 13, 15, 2), (4, 5, 6), (0, 1, 1), (1, 1, 2)),  # failing test case
    ((9, 12, 15, 2), (3, 4, 5), (0, 0, 0), (0, 0, 0)),  # passing valid case
    ((8, 8, 8, 3), (3, 3, 3), (0, 0, 0), (1, 1, 1)),  # like test_conv_3d
]


def same_pads(n, k):
    # keras "same" with stride == size
    g = -(-n // k)
    total = max((g - 1) * k + k - n, 0)
    return total // 2, total - total // 2


def kernel(size, c):
    out_dim = int(np.prod(size)) * c
    k = np.eye(out_dim, dtype="float32").reshape(*size, c, out_dim)
    return mx.array(np.transpose(k, (4, 0, 1, 2, 3)))  # (O, kd, kh, kw, C)


def extract(x, w, size, lo, hi, prepad):
    if prepad:
        x = mx.pad(x, [(0, 0), *zip(lo, hi), (0, 0)])
        lo = hi = (0, 0, 0)
    return mx.conv_general(x, w, stride=list(size), padding=(list(lo), list(hi)))


def reconstruct(p, size, out_size, c):
    b, gd, gh, gw, _ = p.shape
    pd, ph, pw = size
    x = p.reshape(b, gd, gh, gw, pd, ph, pw, c)
    x = mx.transpose(x, (0, 1, 4, 2, 5, 3, 6, 7))
    x = x.reshape(b, gd * pd, gh * ph, gw * pw, c)
    begin = [(g * k - n) // 2 for g, k, n in zip((gd, gh, gw), size, out_size)]
    return x[
        :,
        begin[0] : begin[0] + out_size[0],
        begin[1] : begin[1] + out_size[1],
        begin[2] : begin[2] + out_size[2],
        :,
    ]


def run(device, x_np, w, size, lo, hi, prepad, batch):
    with mx.stream(device):
        x = mx.array(x_np[:batch])
        p = extract(x, w, size, lo, hi, prepad)
        r = reconstruct(p, size, x_np.shape[1:4], x_np.shape[-1])
        mx.eval(p, r)
        return np.array(p), np.array(r)


def report(name, gpu, cpu):
    bad = int((~np.isclose(gpu, cpu, atol=1e-6)).sum())
    print(f"  {name}: {bad}/{gpu.size} wrong", flush=True)
    return bad


rng = np.random.default_rng(0)
failures = 0
for (d, h, w_, c), size, lo, hi in CASES:
    if lo != hi:
        assert (lo, hi) == tuple(zip(*map(same_pads, (d, h, w_), size)))
    x_np = (rng.integers(0, 256, (2, d, h, w_, c)) / 256).astype("float32")
    w = kernel(size, c)
    for prepad, batch in itertools.product((False, True), (2, 1)):
        print(f"{(d, h, w_, c)} size={size} lo={lo} hi={hi} "
              f"prepad={prepad} batch={batch}", flush=True)
        if not mx.metal.is_available():
            _, rc = run(mx.cpu, x_np, w, size, lo, hi, prepad, batch)
            failures += report("round trip cpu vs input", rc, x_np[:batch])
            continue
        pg, rg = run(mx.gpu, x_np, w, size, lo, hi, prepad, batch)
        pc, rc = run(mx.cpu, x_np, w, size, lo, hi, prepad, batch)
        failures += report("conv (patches) gpu vs cpu", pg, pc)
        # Isolates reshape/transpose/slice: GPU reconstruct of CPU patches.
        with mx.stream(mx.gpu):
            rx = reconstruct(mx.array(pc), size, (d, h, w_), c)
            mx.eval(rx)
        failures += report("reconstruct only, gpu vs cpu", np.array(rx), rc)
        failures += report("round trip gpu vs input", rg, x_np[:batch])
        report("round trip cpu vs input", rc, x_np[:batch])

sys.exit(1 if failures else 0)
