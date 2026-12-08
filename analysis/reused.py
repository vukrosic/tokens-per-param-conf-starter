"""Approach-3 fits (L = E + A N^-a + B T^-b, N = all parameters) to the size ladders that already exist in earlier
packs. Writes runs/reused_cells.jsonl (the lr-tuned cells used), runs/reused_fits.json (best tokens per parameter
against compute for each family) and prints the table in PAPER.md Section 3.3.

    python3 analysis/reused.py . [index]     # index defaults to runs/index_rows.jsonl (a copy of the shared run index rows)
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from cells import cells, FAMILIES
from fit_law import fit, pred, nopt

pack = sys.argv[1] if len(sys.argv) > 1 else "."
idx = sys.argv[2] if len(sys.argv) > 2 else os.path.join(pack, "runs", "index_rows.jsonl")
fits, table, allcells = {}, [], []
for f, (fix, extra, label) in FAMILIES.items():
    c = cells(idx, f)
    if len(c) < 10:
        continue
    for x in c:
        x["family"] = f
    allcells += c
    N = np.array([x["P"] for x in c], float); T = np.array([x["T"] for x in c], float); L = np.array([x["loss"] for x in c])
    p = fit(N, T, L)
    rms = float(np.sqrt(((L - pred(p, N, T)) ** 2).mean()))
    Cs = 6 * N * T
    # does the ladder straddle its own fitted optimum? share of cells on each side of tpp*
    tpp_cells = T / N
    Cgrid = np.logspace(math.log10(np.percentile(Cs, 10)), math.log10(np.percentile(Cs, 90)), 12)
    tpp = [float(C / 6 / nopt(p, C) ** 2) for C in Cgrid]
    tmid = float(np.median(tpp))
    below = float((tpp_cells < tmid).mean())
    row = dict(family=f, label=label, cells=len(c), a=p["a"], b=p["b"], E=p["E"], rms=rms,
               C_lo=float(Cs.min()), C_hi=float(Cs.max()), tpp_cells_lo=float(tpp_cells.min()), tpp_cells_hi=float(tpp_cells.max()),
               tpp_star_mid=tmid, share_cells_below=below)
    table.append(row)
    fits[f] = dict(label=label, C=[float(x) for x in Cgrid], tpp_all=tpp, rms=rms, cells=len(c))
os.makedirs(os.path.join(pack, "runs"), exist_ok=True)
with open(os.path.join(pack, "runs", "reused_cells.jsonl"), "w") as fo:
    for x in allcells:
        fo.write(json.dumps(x) + "\n")
# keep a fit only if its optimum lies inside the tokens-per-parameter range its own runs cover (within 1.5x of an edge)
keep = {r["family"]: fits[r["family"]] for r in table
        if r["tpp_cells_lo"] / 1.5 <= r["tpp_star_mid"] <= 1.5 * r["tpp_cells_hi"]}
json.dump(dict(all=fits, table=table, kept=list(keep)), open(os.path.join(pack, "runs", "reused_all.json"), "w"), indent=1)
json.dump(keep, open(os.path.join(pack, "runs", "reused_fits.json"), "w"), indent=1)
print("| family | lr-tuned cells | compute range (FLOPs) | tokens/param in the runs | fitted best tokens/param | fit error (rms loss) |")
print("|---|---|---|---|---|---|")
for r in table:
    print("| %s | %d | %.0e-%.0e | %.2f-%.1f | %.3g | %.3f |" % (r["label"], r["cells"], r["C_lo"], r["C_hi"], r["tpp_cells_lo"],
                                                             r["tpp_cells_hi"], r["tpp_star_mid"], r["rms"]))
