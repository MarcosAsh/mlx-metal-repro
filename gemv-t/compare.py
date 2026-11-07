# Median stock vs patched timings from ab.py runs: compare.py DIR
import glob, json, statistics, sys

d = sys.argv[1]
runs = {v: [json.load(open(f))["t"] for f in sorted(glob.glob(f"{d}/{v}_*.json"))] for v in ("stock", "patched")}
print(f"{len(runs['stock'])} stock and {len(runs['patched'])} patched runs")
rows = []
for key in runs["stock"][0]:
    med = {v: [statistics.median(r[key][i] for r in runs[v]) for i in (0, 1)] for v in runs}
    rows.append((key, med["stock"][0] / med["patched"][0], med["stock"][1] / med["patched"][1], med))
print(f"{'K,N,dtype':22s} {'stock us':>9s} {'patched':>9s} {'chained':>8s} {'streamed':>9s}")
for key, c, s, med in rows:
    flag = "  <-- slower" if min(c, s) < 0.95 else ""
    print(f"{key:22s} {med['stock'][0]*1e6:9.1f} {med['patched'][0]*1e6:9.1f} {c:7.2f}x {s:8.2f}x{flag}")
print(f"worst chained {min(r[1] for r in rows):.2f}x, worst streamed {min(r[2] for r in rows):.2f}x")
