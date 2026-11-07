# Runs every case in its own process so crashes are reported, not fatal.
import os
import subprocess
import sys

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cases import CASES  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
devs = ["cpu"] + (["gpu"] if mx.metal.is_available() else [])
print("mlx", mx.__version__, "devices", devs, flush=True)
for name, (_, cdevs) in CASES.items():
    for dev in devs:
        if dev not in cdevs:
            continue
        try:
            p = subprocess.run(
                [sys.executable, os.path.join(here, "cases.py"), name, dev],
                capture_output=True, text=True, timeout=300,
            )
            lines = [l for l in p.stdout.splitlines() if l.startswith("RESULT")]
            if p.returncode != 0 and not lines:
                err = (p.stderr.strip().splitlines() or [""])[-1][:120]
                out = f"BUG crash rc={p.returncode} {err}"
            else:
                out = lines[-1][7:] if lines else "?? no result"
        except subprocess.TimeoutExpired:
            out = "BUG timeout"
        print(f"{name:40s} {dev:3s} {out}", flush=True)
