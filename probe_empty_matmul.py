# Empty matmul readback on the GPU, each case in its own process.
import subprocess
import sys

CASES = {
    "m0": "mx.zeros((0, 4)) @ mx.ones((4, 3))",
    "m0_plus1": "mx.zeros((0, 4)) @ mx.ones((4, 3)) + 1",
    "k0": "mx.zeros((3, 0)) @ mx.ones((0, 2))",
    "n0": "mx.ones((3, 4)) @ mx.zeros((4, 0))",
    "batched": "mx.zeros((2, 0, 4)) @ mx.ones((2, 4, 3)) * 2",
    "bf16": "((mx.zeros((0, 4), mx.bfloat16) @ mx.ones((4, 3), mx.bfloat16)) + 1).astype(mx.float32)",
    "compiled": "mx.compile(lambda x: x * 2 + 1)(mx.zeros((0, 32)) @ mx.zeros((32, 16)))",
    "addmm": "mx.addmm(mx.ones((0, 3)), mx.zeros((0, 4)), mx.ones((4, 3)))",
}

if len(sys.argv) > 1:
    import mlx.core as mx
    import numpy as np

    mx.set_default_device(mx.gpu)
    r = eval(CASES[sys.argv[1]])
    mx.eval(r)
    a = np.array(r)
    print(f"{sys.argv[1]} {a.shape} {a.ravel()[:2].tolist()}")
else:
    for name in CASES:
        p = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True)
        out = (p.stdout.strip() or p.stderr.strip()[-80:]).replace("\n", " ")
        print(f"{name}: exit {p.returncode} {out}", flush=True)
