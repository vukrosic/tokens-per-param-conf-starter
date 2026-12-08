"""Figure 2 (baseline rules: loss above the best size) and Figure 3 (reused size ladders: where their runs sit against
their fitted best ratio). Reads runs/summary.json and runs/reused_all.json.

    python3 analysis/extra_figs.py .
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pack = sys.argv[1] if len(sys.argv) > 1 else "."
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
s = json.load(open(os.path.join(pack, "runs", "summary.json")))

# Figure 2: one group of bars per rule, one bar per interior IsoFLOP curve
curves = [("batch 16", 1e10), ("batch 16", 3e10), ("batch 16", 1e11), ("batch 64", 1e11)]
short = {"Hoffmann et al. 2022: 20 tokens per parameter": "Hoffmann\n20/param",
         "Qiu et al. 2025 (Muon): 7.4 tokens per parameter": "Qiu, Muon\n7.4/param",
         "Hoffmann et al. 2022 approach-3 fit": "Hoffmann\nloss fit",
         "Besiroglu et al. 2024 refit": "Besiroglu\nrefit",
         "Bi et al. 2024 (DeepSeek LLM) fit": "DeepSeek\nfit"}
fig, ax = plt.subplots(figsize=(3.3, 2.3))
names = list(short)
w = 0.2
cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(curves)))
for j, ((st, C), col) in enumerate(zip(curves, cols)):
    vals = []
    for n in names:
        v = [x for x in s["settings"][st]["baselines"][n] if x["C"] == C]
        vals.append(v[0]["excess"] if v else np.nan)
    ax.bar(np.arange(len(names)) + (j - 1.5) * w, vals, w, color=col, label="%.0e FLOPs, %s" % (C, st))
ax.set_xticks(range(len(names))); ax.set_xticklabels([short[n] for n in names], fontsize=6)
ax.set_ylabel("loss above the best size")
ax.legend(frameon=False, fontsize=5.5)
fig.tight_layout(); fig.savefig(os.path.join(pack, "figs", "fig2_rules.png"), dpi=200)

# Figure 3: reused ladders
r = json.load(open(os.path.join(pack, "runs", "reused_all.json")))
tab = sorted(r["table"], key=lambda x: x["tpp_star_mid"])
fig, ax = plt.subplots(figsize=(3.3, 2.3))
for i, t in enumerate(tab):
    kept = t["family"] in r["kept"]
    ax.plot([t["tpp_cells_lo"], t["tpp_cells_hi"]], [i, i], "-", lw=4, color="tab:blue" if kept else "0.7", solid_capstyle="butt")
    ax.plot(t["tpp_star_mid"], i, "D", color="k" if kept else "tab:red", ms=4)
ax.set_yticks(range(len(tab))); ax.set_yticklabels([t["label"] for t in tab], fontsize=5)
ax.set_xscale("log"); ax.set_xlabel("tokens per parameter")
ax.axvspan(4.5, 8.0, color="tab:green", alpha=0.15, lw=0)
ax.set_ylim(-0.6, len(tab) + 0.4)
ax.text(5.6, len(tab) + 0.4, "IsoFLOP\nbest", fontsize=5.5, color="tab:green", ha="center", va="top")
ax.set_title("bar: runs' range; diamond: fitted best", fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(pack, "figs", "fig3_reused.png"), dpi=200)
