"""Lr-tuned cells (best loss over the learning-rate sweep) for each reused family of runs."""
import json, collections, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from explore_lib import load
V = 1024
FAMILIES = {
 # name: (fix dict, extra free knobs, description)
 "A_b8_seq64":   ({"eval_tokens": 16384, "seq": 64, "batch": 8}, [], "batch 8, window 64, cosine"),
 "B_b8_seq64_noqk": ({"eval_tokens": 16384, "seq": 64, "batch": 8, "qk_norm": 0}, [], "batch 8, window 64, no QK-norm"),
 "C_b16_seq64_1L": ({"eval_tokens": 8192, "seq": 64, "res_alpha": 1.0}, [], "batch 16, window 64, 1/L branches"),
 "D_b16_seq64":  ({"eval_tokens": 8192, "seq": 64}, [], "batch 16, window 64, cosine"),
 "F_b16_seq64_e32k": ({"eval_tokens": 32768, "seq": 64}, [], "batch 16, window 64, cosine (long runs)"),
 "G_b8_seq64_e32k": ({"eval_tokens": 32768, "seq": 64, "batch": 8}, [], "batch 8, window 64, cosine (long runs)"),
 "H_wsd": ({"eval_tokens": 65536, "seq": 64, "sched": "wsd"}, ["decay"], "batch 16, window 64, WSD, best decay"),
 "I_b8_seq128": ({"eval_tokens": 65536, "seq": 128, "batch": 8}, [], "batch 8, window 128, cosine"),
}
def cells(idx, fam, min_lr=3, allow_edge=False):
    fix, extra, _ = FAMILIES[fam]
    by = collections.defaultdict(list)
    for k, r in load(idx, fix, extra):
        by[(k["d"], k["layers"], k["heads"], k["steps"])].append((r["val_loss"], k["lr"], r))
    out = []
    for (d, L, h, s), v in by.items():
        lrs = sorted({x[1] for x in v})
        v.sort(key=lambda x: x[0])
        best = v[0]
        edge = len(lrs) > 1 and best[1] in (lrs[0], lrs[-1])
        if len(lrs) < min_lr or (edge and not allow_edge):
            continue
        P = best[2]["params"]; T = best[2]["tokens"]
        out.append(dict(d=d, layers=L, heads=h, steps=s, lr=best[1], loss=best[0], P=P, NE=P - 2 * V * d,
                        T=T, n_lr=len(lrs), src=best[2]["src"]))
    return out
if __name__ == "__main__":
    idx = sys.argv[1]
    for f in FAMILIES:
        c = cells(idx, f)
        if not c: print(f, 0); continue
        tpp = [x["T"] / x["P"] for x in c]
        print(f, len(c), "P %.0e-%.0e" % (min(x["P"] for x in c), max(x["P"] for x in c)),
              "T %.0e-%.0e" % (min(x["T"] for x in c), max(x["T"] for x in c)), "TPP %.2f-%.2f" % (min(tpp), max(tpp)))
