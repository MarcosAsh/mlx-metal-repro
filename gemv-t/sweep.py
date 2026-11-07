# Sweep gemv_t tile configs (x @ W with W [K, N] row-major, one row of x) on the
# current GPU. Needs an mlx JIT build with tune-hook.diff applied.
#
# "chained": each matmul consumes the previous output, like a decode step.
# "streamed": independent matmuls, the GPU can overlap them.
# Weights are distinct copies totalling WEIGHT_MB so nothing stays in cache.
# Each number is the median over ROUNDS shuffled rounds of a best of REPS.
import csv, os, platform, random, statistics, subprocess, sys, time
import mlx.core as mx

WEIGHT_MB = int(os.environ.get("WEIGHT_MB", 256))
REPS = int(os.environ.get("REPS", 3))
ROUNDS = int(os.environ.get("ROUNDS", 5))
dt = mx.bfloat16

# (K, N, where it shows up)
SHAPES = [
    (2048, 512, "llama3.2-1b k/v"),
    (2048, 2048, "llama3.2-1b q/o"),
    (2048, 8192, "llama3.2-1b gate/up"),
    (8192, 2048, "llama3.2-1b down"),
    (4096, 1024, "llama3-8b k/v"),
    (4096, 4096, "llama3-8b q/o"),
    (4096, 14336, "llama3-8b gate/up"),
    (14336, 4096, "llama3-8b down"),
    (1024, 4096, "small up"),
    (4096, 256, "narrow out"),
    (512, 512, "small square"),
    (2048, 128256, "lm head"),
]

# bm, bn, sm, sn, tm, tn. bm > 1 splits K across simdgroups in a threadgroup.
CONFIGS = [
    None,  # stock dispatch
    (1, 2, 8, 4, 4, 4),
    (1, 4, 8, 4, 4, 4),
    (1, 8, 8, 4, 4, 4),
    (1, 16, 8, 4, 4, 4),
    (1, 16, 4, 8, 4, 4),
    (1, 4, 4, 8, 4, 4),
    (1, 8, 4, 8, 4, 4),
    (2, 4, 8, 4, 4, 4),
    (2, 8, 8, 4, 4, 4),
    (4, 2, 8, 4, 4, 4),
    (4, 4, 8, 4, 4, 4),
    (4, 8, 8, 4, 4, 4),
    (8, 2, 8, 4, 4, 4),
    (8, 4, 8, 4, 4, 4),
    (2, 8, 4, 8, 4, 4),
    (4, 4, 4, 8, 4, 4),
    (1, 8, 8, 4, 4, 2),
    (2, 8, 8, 4, 4, 2),
]

# SWEEP_CONFIGS="4,2,8,4,4,4;1,8,8,4,4,4" limits the sweep to stock plus these.
if os.environ.get("SWEEP_CONFIGS"):
    CONFIGS = [None] + [tuple(map(int, c.split(","))) for c in os.environ["SWEEP_CONFIGS"].split(";")]

# SWEEP_SHAPES="14336,4096;8192,2048" limits the sweep to these (K, N).
if os.environ.get("SWEEP_SHAPES"):
    keep = {tuple(map(int, x.split(","))) for x in os.environ["SWEEP_SHAPES"].split(";")}
    SHAPES = [s for s in SHAPES if s[:2] in keep]


def stock_config(K, N):
    # Mirrors gemv_axbpy's transpose_mat branch, for labelling only.
    sm, sn = (4, 8) if K >= 8192 and N >= 2048 else (8, 4)
    bn = 16 if N >= 2048 else 4 if N >= 512 else 2
    return (1, bn, sm, sn, 4, 1 if N < 4 else 4)


def label(cfg):
    return "stock" if cfg is None else "bm%d bn%d sm%d sn%d tm%d tn%d" % cfg


def n_tgp(cfg, N):
    bm, bn, sm, sn, tm, tn = cfg
    return -(-N // (bn * sn * tn))


def fix(y, K):
    n = y.shape[-1]
    return y[..., :K] if n >= K else mx.concatenate([y] * -(-K // n), -1)[..., :K]


def best_time(fn, n):
    mx.eval(fn())
    best = 1e9
    for _ in range(REPS):
        t = time.perf_counter()
        mx.eval(fn())
        best = min(best, (time.perf_counter() - t) / n)
    return best


def device_name():
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    return info.get("device_name", "?"), info.get("architecture", "?")


def main(out_csv):
    name, arch = device_name()
    chip = ""
    if platform.system() == "Darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip()
    print(f"device {name} arch {arch} chip {chip} mlx {mx.__version__}", flush=True)
    rows = []
    for K, N, where in SHAPES:
        copies = max(2, int(WEIGHT_MB * 2**20 // (K * N * 2)))
        ws = [(mx.random.normal((K, N)) * 0.02).astype(dt) for _ in range(copies)]
        wts = [mx.contiguous(w.T) for w in ws]
        x0 = mx.random.normal((1, K)).astype(dt)
        mx.eval(ws, wts, x0)
        ref = mx.matmul(x0.astype(mx.float32), ws[0].astype(mx.float32), stream=mx.cpu)
        mx.eval(ref)
        tol = 2e-2 * float(mx.abs(ref).max()) + 1e-3

        def timings(mm, weights):
            def chained():
                x = x0
                for w in weights:
                    x = fix(mm(x, w), K)
                return x
            def streamed():
                return [mm(x0, w) for w in weights]
            return best_time(chained, len(weights)), best_time(streamed, len(weights))

        def use(cfg):
            if cfg is None:
                os.environ.pop("MLX_GEMV_T_CONFIG", None)
            else:
                os.environ["MLX_GEMV_T_CONFIG"] = ",".join(map(str, cfg))

        stock = stock_config(K, N)
        print(f"\nK={K} N={N} ({where}), {copies} copies, stock {label(stock)} "
              f"-> {n_tgp(stock, N)} threadgroups", flush=True)
        # (name, cfg, matmul, weights, max_err)
        variants = [("W.T gemv", None, lambda x, w: x @ w.T, wts, 0.0)]
        for cfg in CONFIGS:
            if cfg is not None:
                bm, bn, sm, sn, tm, tn = cfg
                if sm * sn != 32 or 32 * bn * bm > 1024:
                    continue
            use(cfg)
            try:
                err = float(mx.abs((x0 @ ws[0]).astype(mx.float32) - ref).max())
            except Exception as e:  # a config the kernel cannot build
                print(f"  {label(cfg):34s} FAILED {type(e).__name__}: {e}"[:200], flush=True)
                continue
            variants.append((label(cfg), cfg, lambda x, w: x @ w, ws, err))
        # Interleave the variants over shuffled rounds so drift does not pick the winner.
        times = {v[0]: ([], []) for v in variants}
        rng = random.Random(K * 100003 + N)
        for _ in range(ROUNDS):
            order = variants[:]
            rng.shuffle(order)
            for name, cfg, mm, weights, _ in order:
                use(cfg)
                c, s = timings(mm, weights)
                times[name][0].append(c)
                times[name][1].append(s)
        use(None)
        med = {n: (statistics.median(c), statistics.median(s)) for n, (c, s) in times.items()}
        stock_c = med["stock"][0]
        sc = times["stock"][0]
        print(f"  stock spread over {ROUNDS} rounds: {(max(sc) - min(sc)) / stock_c * 100:.1f}%")
        for name, cfg, _, _, err in variants:
            c, s = med[name]
            ok = err <= tol
            eff = stock if name in ("stock", "W.T gemv") else cfg
            tg = "" if name == "W.T gemv" else n_tgp(eff, N)
            print(f"  {name:34s} chained {c*1e6:8.1f} us  streamed {s*1e6:8.1f} us  "
                  f"tgps {str(tg):>5s}  {stock_c / c:5.2f}x vs stock"
                  f"{'' if ok else '  WRONG err %.3g' % err}", flush=True)
            rows.append(dict(K=K, N=N, where=where, config=name, tgps=tg, chained_us=c * 1e6,
                             streamed_us=s * 1e6, max_err=err, ok=ok))
        os.environ.pop("MLX_GEMV_T_CONFIG", None)
        del ws, wts
        mx.clear_cache()
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nbest correct config per shape, chained:")
    for K, N, where in SHAPES:
        rs = [r for r in rows if r["K"] == K and r["N"] == N and r["ok"]]
        st = next(r for r in rs if r["config"] == "stock")
        oi = next(r for r in rs if r["config"] == "W.T gemv")
        b = min((r for r in rs if r["config"] != "W.T gemv"), key=lambda r: r["chained_us"])
        print(f"  K={K:6d} N={N:6d} stock {st['chained_us']:8.1f}  W.T {oi['chained_us']:8.1f}  "
              f"best {b['chained_us']:8.1f} ({b['config']}, streamed {b['streamed_us']:.1f} "
              f"vs stock {st['streamed_us']:.1f})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gemv_t_sweep.csv")
