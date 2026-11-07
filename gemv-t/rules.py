import csv, sys
def load(p):
    d = {}
    for r in csv.DictReader(open(p)):
        d[(int(r["K"]), int(r["N"]), r["config"])] = float(r["chained_us"]), float(r["streamed_us"])
    return d
M4, M1 = load(sys.argv[1]), load(sys.argv[2])
shapes = sorted({(k, n) for k, n, _ in M4})
L = lambda c: "bm%d bn%d sm%d sn%d tm%d tn%d" % c
def stock(K, N):
    sm, sn = (4, 8) if K >= 8192 and N >= 2048 else (8, 4)
    return (1, 16 if N >= 2048 else 4 if N >= 512 else 2, sm, sn, 4, 4)
def get(d, K, N, c):
    return d.get((K, N, L(c))) or (d[(K, N, "stock")] if c == stock(K, N) else None)
rules = {}
def rule(f): rules[f.__name__] = f; return f
@rule
def no_sm4(K, N):  # drop only the K>=8192 special case
    return (1, 16 if N >= 2048 else 4 if N >= 512 else 2, 8, 4, 4, 4)
@rule
def bn8_cap(K, N):  # no special case, bn capped at 8 below vocab width
    return (1, 8 if N >= 2048 else 4 if N >= 512 else 2, 8, 4, 4, 4) if N < 65536 else stock(K, N)
@rule
def splitk(K, N):  # split K when K >= 4N, else bn8 cap
    if N >= 65536: return stock(K, N)
    if K >= 4 * N:
        return (4, 2, 8, 4, 4, 4) if N <= 1024 else (1, 8, 8, 4, 4, 4)
    return (1, 8 if N >= 2048 else 4 if N >= 512 else 2, 8, 4, 4, 4)
@rule
def splitk2(K, N):  # split K by N size, K >= 2N
    if N >= 65536: return stock(K, N)
    if N <= 1024 and K >= 2 * N:
        return (4, 2, 8, 4, 4, 4)
    return (1, 8 if N >= 2048 else 4 if N >= 512 else 2, 8, 4, 4, 4)
print(f"{'shape':>14s} | " + " | ".join(f"{n:>15s}" for n in rules) + " |  best M4 / M1")
tot = {n: [0, 0, 0, 0] for n in rules}
for K, N in shapes:
    cells = []
    for n, f in rules.items():
        c = f(K, N); a, b = get(M4, K, N, c), get(M1, K, N, c)
        s4, s1 = M4[(K, N, "stock")][0], M1[(K, N, "stock")][0]
        if a is None or b is None: cells.append(f"{'n/a':>15s}"); continue
        tot[n][0] += s4; tot[n][1] += a[0]; tot[n][2] += s1; tot[n][3] += b[0]
        cells.append(f"{s4/a[0]:5.2f}x {s1/b[0]:5.2f}x  ")
    b4 = min(v[0] for (k, nn, c), v in M4.items() if (k, nn) == (K, N) and c != "W.T gemv")
    b1 = min(v[0] for (k, nn, c), v in M1.items() if (k, nn) == (K, N) and c != "W.T gemv")
    print(f"{K:6d}x{N:<7d} | " + " | ".join(cells) + f" | {M4[(K,N,'stock')][0]/b4:4.2f}x {M1[(K,N,'stock')][0]/b1:4.2f}x")
print("sum of all shapes, M4 / M1 speedup:", {n: f"{t[0]/t[1]:.3f} / {t[2]/t[3]:.3f}" for n, t in tot.items()})
# streamed regressions for the rules on M4
for n, f in rules.items():
    worst = min((M4[(K, N, "stock")][1] / get(M4, K, N, f(K, N))[1], K, N) for K, N in shapes)
    print(f"{n}: worst streamed M4 {worst[0]:.2f}x at {worst[1]}x{worst[2]}")

def tgp_rule(T=16, min_sg=8):
    def f(K, N):
        bm, bn, sm, sn, tm, tn = stock(K, N)
        n_tgp = lambda: -(-N // (bn * sn * tn))
        if n_tgp() < T and sn == 8:
            sm, sn = 8, 4
        while n_tgp() < T and bn > 2:
            bn //= 2
        if n_tgp() < T or bn < 4:
            bm = max(1, min(8, min_sg // bn))
        return (bm, bn, sm, sn, tm, tn)
    f.__name__ = f"tgp{T}_sg{min_sg}"
    return f
print()
for T, sg in ((16, 8), (16, 4), (12, 8), (32, 8)):
    f = tgp_rule(T, sg); r = []
    t = [0, 0]
    for K, N in shapes:
        c = f(K, N); a = get(M4, K, N, c)
        s4 = M4[(K, N, "stock")]
        b4 = min(v[0] for (k, nn, cc), v in M4.items() if (k, nn) == (K, N) and cc != "W.T gemv")
        if a is None: r.append(f"{K}x{N} n/a {L(c)}"); continue
        t[0] += s4[0]; t[1] += a[0]
        r.append(f"{K:6d}x{N:<7d} {L(c):24s} chained {s4[0]/a[0]:4.2f}x (best {s4[0]/b4:4.2f}x) streamed {s4[1]/a[1]:4.2f}x")
    print(f.__name__, f"sum {t[0]/t[1]:.3f}x"); print("\n".join("   " + x for x in r))
