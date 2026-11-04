# sweep mx.conv_general 1D on Metal vs the CPU stream: which factors trigger the wrong tail
import itertools, collections
import numpy as np
import mlx.core as mx
rng = np.random.default_rng(1)
fails = collections.Counter(); totals = collections.Counter(); examples = []
for L, C, O, K, pads, grp, layout in itertools.product((8, 16, 33), (1, 2, 4), (1, 2, 4, 5), (1, 2, 3),
                                                      ((0, 1), (0, 2), (1, 2), (1, 0)), ("1", "C"), ("contig", "T")):
    groups = 1 if grp == "1" else C
    if O % groups:
        continue
    xn = rng.standard_normal((2, L, C)).astype(np.float32)
    wn = rng.standard_normal((O, K, C // groups)).astype(np.float32)
    x = mx.array(xn) if layout == "contig" else mx.swapaxes(mx.array(np.ascontiguousarray(xn.transpose(0, 2, 1))), 1, 2)
    w = mx.array(wn)
    g = mx.conv_general(x, w, padding=([pads[0]], [pads[1]]), groups=groups, stream=mx.gpu)
    c = mx.conv_general(x, w, padding=([pads[0]], [pads[1]]), groups=groups, stream=mx.cpu)
    e = float(np.abs(np.array(g) - np.array(c)).max())
    key = (pads, grp, layout, O)
    totals[key] += 1
    if e > 1e-4:
        fails[key] += 1
        if len(examples) < 6:
            examples.append((L, C, O, K, pads, groups, layout, round(e, 3)))
print("fail/total by (pads, groups, layout, O):")
for k in sorted(totals):
    print(" ", k, f"{fails[k]}/{totals[k]}")
print("examples (L, C, O, K, pads, groups, layout, err):", examples)
