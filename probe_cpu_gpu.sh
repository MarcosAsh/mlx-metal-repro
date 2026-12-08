# Each case in its own process so a crash shows as an exit code
for dev in gpu cpu; do
  for case in take put; do
    python - "$dev" "$case" <<'PY'
import sys
import mlx.core as mx
dev, case = sys.argv[1], sys.argv[2]
mx.set_default_device(mx.gpu if dev == "gpu" else mx.cpu)
a, i = mx.zeros((3, 0)), mx.zeros((3, 2), mx.int32)
try:
    if case == "take":
        out = mx.take_along_axis(a, i, axis=1)
    else:
        out = mx.put_along_axis(a, i, mx.array(1.0), axis=1)
    mx.eval(out)
    print(f"{dev} {case}: returns {out.shape} {out.tolist()}")
except Exception as e:
    print(f"{dev} {case}: raises {type(e).__name__}: {e}")
PY
    echo "  ($dev $case exit code $?)"
  done
done
