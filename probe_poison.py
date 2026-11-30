# Probe how a failed CPU op feeding a GPU op surfaces its error.
import sys
import time

import mlx.core as mx


def attempt(label, f):
    try:
        r = f()
        print(f"{label}: ok {r}", flush=True)
    except Exception as e:
        print(f"{label}: RAISES {str(e)[:70]}", flush=True)


def bad_y():
    with mx.stream(mx.cpu):
        bad = mx.linalg.inv(mx.zeros((3, 3)))
    return bad + 1


variant = sys.argv[1]
mx.set_default_device(mx.gpu)
if variant == "plain":
    y = bad_y()
    attempt("eval y", lambda: (mx.eval(y), y.tolist())[1])
    attempt("eval z", lambda: mx.eval(mx.exp(mx.array([1.0]))))
    attempt("eval z2", lambda: mx.eval(mx.exp(mx.array([1.0]))))
    attempt("sync cpu", lambda: mx.synchronize(mx.cpu))
    attempt("sync cpu2", lambda: mx.synchronize(mx.cpu))
elif variant == "sleep":
    y = bad_y()
    attempt("eval y", lambda: mx.eval(y))
    time.sleep(0.5)
    attempt("sync gpu", lambda: mx.synchronize())
    attempt("eval z", lambda: mx.eval(mx.exp(mx.array([1.0]))))
    attempt("sync cpu", lambda: mx.synchronize(mx.cpu))
elif variant == "cpu_only":
    with mx.stream(mx.cpu):
        bad = mx.linalg.inv(mx.zeros((3, 3)))
        attempt("eval bad", lambda: mx.eval(bad))
        attempt("eval z", lambda: mx.eval(mx.exp(mx.array([1.0]))))
elif variant == "async":
    y = bad_y()
    attempt("async_eval y", lambda: mx.async_eval(y))
    attempt("y.item", lambda: y.sum().item())
    attempt("eval z", lambda: mx.eval(mx.exp(mx.array([1.0]))))
elif variant == "loop":
    # How often the first eval sees the error.
    n_first = n_next = 0
    for i in range(50):
        y = bad_y()
        try:
            mx.eval(y)
        except Exception:
            n_first += 1
        try:
            mx.eval(mx.exp(mx.array([1.0])))
        except Exception:
            n_next += 1
        try:
            mx.synchronize(mx.cpu)
        except Exception:
            pass
        try:
            mx.synchronize()
        except Exception:
            pass
    print(f"loop: first eval raised {n_first}/50, next eval raised {n_next}/50")
