# Times depthwise conv1d (groups == C == O, stride 1) on the default device.
# Usage: python bench_dwconv1d.py [rounds]
import statistics
import sys
import time

import mlx.core as mx

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 7
ITERS = 50

# (B, L, C, K, (pad_lo, pad_hi), dtype, note)
CASES = [
    (1, 16384, 1024, 4, (0, 0), mx.float16, "fast path"),
    (8, 4096, 512, 4, (0, 0), mx.float32, "fast path"),
    (8, 4096, 512, 4, (0, 0), mx.float16, "fast path"),
    (32, 1024, 256, 3, (0, 0), mx.float32, "fast path"),
    (16, 2048, 64, 7, (0, 0), mx.bfloat16, "fast path"),
    (64, 1024, 1, 2, (0, 0), mx.float32, "fast path, C=1"),
    (32, 1024, 256, 3, (1, 1), mx.float32, "control, never fast path"),
    (8, 4096, 512, 4, (3, 0), mx.float32, "control, never fast path"),
    (8, 4096, 512, 2, (0, 1), mx.float32, "affected"),
    (8, 4096, 512, 4, (1, 2), mx.float32, "control, never fast path"),
    (8, 4096, 512, 4, (0, 3), mx.float32, "affected"),
    (8, 4096, 512, 4, (0, 3), mx.float16, "affected"),
    (64, 1024, 1, 2, (0, 1), mx.float32, "affected, C=1"),
    (64, 1024, 4, 3, (0, 2), mx.float32, "affected, C=4"),
]


def bench(fn):
    for _ in range(5):
        mx.eval(fn())
    times = []
    for _ in range(ROUNDS):
        tic = time.perf_counter()
        for _ in range(ITERS):
            mx.eval(fn())
        times.append((time.perf_counter() - tic) / ITERS * 1e6)
    return statistics.median(times)


def main():
    mx.random.seed(0)
    print(mx.__version__, mx.default_device(), mx.device_info().get("device_name", ""))
    print("B,L,C,K,pad,dtype,us,note")
    for B, L, C, K, (lo, hi), dtype, note in CASES:
        x = mx.random.normal((B, L, C)).astype(dtype)
        w = mx.random.normal((C, K, 1)).astype(dtype)
        mx.eval(x, w)
        f = lambda: mx.conv_general(x, w, padding=([lo], [hi]), groups=C)
        print(f"{B},{L},{C},{K},({lo};{hi}),{dtype},{bench(f):.1f},{note}")

    # Input grad of a flipped (transposed style) conv: pad (K-1, 0) forward
    # gives pad (0, K-1) in the grad conv.
    B, L, C, K = 8, 4096, 512, 4
    x = mx.random.normal((B, L, C))
    w = mx.random.normal((C, K, 1))
    cot = mx.random.normal((B, L, C))
    mx.eval(x, w, cot)
    g = mx.grad(
        lambda a: (
            mx.conv_general(a, w, padding=([K - 1], [0]), flip=True, groups=C) * cot
        ).sum()
    )
    print(f"{B},{L},{C},{K},grad of flip ({K-1};0),float32,{bench(lambda: g(x)):.1f},affected (grad)")


if __name__ == "__main__":
    main()
