"""Fit L = E + A N^-a + B T^-b to lr-tuned cells (Hoffmann et al. 2022, approach 3, Huber loss on log L),
then report the compute-optimal tokens per parameter at fixed compute C = 6 N T."""
import json, math, sys, os
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from cells import cells, FAMILIES

def huber(r, d=1e-3):
    a = np.abs(r); return np.where(a < d, 0.5 * r * r, d * (a - 0.5 * d))

def fit(N, T, L):
    N, T, L = map(np.asarray, (N, T, L))
    best = None
    for e0 in (0.5, 1.5, 2.5):
        for a0 in (0.2, 0.5, 0.8):
            for b0 in (0.2, 0.5, 0.8):
                x0 = [math.log(e0), 3.0, a0, 3.0, b0]
                def obj(x):
                    lE, lA, a, lB, b = x
                    pred = np.logaddexp(np.logaddexp(lE, lA - a * np.log(N)), lB - b * np.log(T))
                    return huber(pred - np.log(L)).sum()
                r = minimize(obj, x0, method="L-BFGS-B",
                             bounds=[(-3, 2), (-5, 30), (0.02, 2), (-5, 30), (0.02, 2)])
                if best is None or r.fun < best.fun: best = r
    lE, lA, a, lB, b = best.x
    return dict(E=math.exp(lE), A=math.exp(lA), a=a, B=math.exp(lB), b=b, obj=best.fun)

def pred(p, N, T):
    return p["E"] + p["A"] * N ** -p["a"] + p["B"] * T ** -p["b"]

def nopt(p, C):
    G = (p["a"] * p["A"] / (p["b"] * p["B"])) ** (1 / (p["a"] + p["b"]))
    return G * (C / 6) ** (p["b"] / (p["a"] + p["b"]))

if __name__ == "__main__":
    idx = sys.argv[1]; count = sys.argv[2] if len(sys.argv) > 2 else "P"
    for f in FAMILIES:
        c = cells(idx, f)
        if len(c) < 10: continue
        N = [x[count] for x in c]; T = [x["T"] for x in c]; L = [x["loss"] for x in c]
        p = fit(N, T, L)
        res = np.array(L) - pred(p, np.array(N, float), np.array(T, float))
        Cs = sorted(6 * n * t for n, t in zip(N, T))
        clo, chi = Cs[len(Cs) // 10], Cs[-len(Cs) // 10 - 1]
        out = []
        for C in (clo, math.sqrt(clo * chi), chi):
            n = nopt(p, C); out.append("C=%.1e N*=%.2e TPP*=%.2f" % (C, n, C / 6 / n / n))
        print(f, len(c), "a=%.2f b=%.2f E=%.2f rms=%.4f" % (p["a"], p["b"], p["E"], float(np.sqrt((res ** 2).mean()))),
              "TPP~C^%.2f" % ((p["a"] - p["b"]) / (p["a"] + p["b"])), "|", "; ".join(out))
