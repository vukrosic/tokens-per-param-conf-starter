"""IsoFLOP analysis (Hoffmann et al. 2022, approach 2) of the new width-ladder runs, plus approach-3 fits of reused
families, the baseline scores and Figure 1.

    python3 analysis/isoflop.py .            # reads runs/new.jsonl and runs/reused_cells.json, writes runs/summary.json, figs/

C = 6 N T FLOPs with N = all parameters (embeddings and output head included) and T = training tokens.
For each budget: best loss over the learning-rate sweep for each width, a parabola in log N through the
three lowest points and their neighbours gives the best size N*; best tokens per parameter = (C / 6) / N*^2.
"""
import json, math, os, sys, collections
import numpy as np

V = 1024
MAX_S = 10.0
SETTINGS = {"iso_": "batch 16", "b64_": "batch 64"}


def load_rows(path):
    out = []
    for l in open(path):
        r = json.loads(l)
        if r.get("diverged") or not math.isfinite(r.get("val_loss", float("nan"))):
            continue
        if r.get("seconds", 0) > MAX_S:   # the 10-second rule: slower runs are left out
            continue
        out.append(r)
    return out


def budget_of(tag):
    return float(tag.split("_")[1][1:])


def iso_cells(rows, prefix="iso_"):
    """best loss over lr for each (budget, width); also flags a best lr at the sweep edge."""
    by = collections.defaultdict(list)
    for r in rows:
        if not r["tag"].startswith(prefix):
            continue
        c = r["config"]
        by[(budget_of(r["tag"]), c["d"])].append(r)
    cells = []
    for (C, d), rs in sorted(by.items()):
        rs.sort(key=lambda r: r["val_loss"])
        lrs = sorted(r["config"]["lr"] for r in rs)
        b = rs[0]
        T = b["config"]["steps"] * b["config"]["batch"] * b["config"]["seq"]
        cells.append(dict(C=C, d=d, P=b["params"], NE=b["params"] - 2 * V * d, T=T, steps=b["config"]["steps"],
                          lr=b["config"]["lr"], loss=b["val_loss"], n_lr=len(lrs),
                          lr_edge=len(lrs) > 1 and b["config"]["lr"] in (lrs[0], lrs[-1])))
    return cells


def parabola_min(x, y):
    """vertex of a least-squares parabola y = a x^2 + b x + c through all points; None if not convex."""
    a, b, c = np.polyfit(x, y, 2)
    if a <= 0:
        return None
    xv = -b / (2 * a)
    return xv, a * xv * xv + b * xv + c, (a, b, c)


def best_size(cells_C):
    """N* from a parabola in log10 N through the lowest point and its neighbours (at least 3 points, up to 5)."""
    cs = sorted(cells_C, key=lambda c: c["P"])
    i = min(range(len(cs)), key=lambda k: cs[k]["loss"])
    lo, hi = max(0, i - 2), min(len(cs), i + 3)
    sub = cs[lo:hi]
    if len(sub) < 3:
        return None
    x = np.log10([c["P"] for c in sub]); y = np.array([c["loss"] for c in sub])
    pm = parabola_min(x, y)
    if pm is None:
        return None
    xv, yv, coef = pm
    edge = i in (0, len(cs) - 1)
    return dict(N=10 ** xv, loss=yv, coef=list(coef), edge=edge, xlo=float(x.min()), xhi=float(x.max()))


# Published rules for choosing model size at a fixed compute budget (baselines/README.md).
def rule_sizes(C):
    out = {}
    out["Hoffmann et al. 2022: 20 tokens per parameter"] = math.sqrt(C / 6 / 20)
    out["Qiu et al. 2025 (Muon): 7.4 tokens per parameter"] = math.sqrt(C / 6 / 7.4)
    # Hoffmann approach-3 fit: E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28
    def n3(A, a, B, b):
        G = (a * A / (b * B)) ** (1 / (a + b)); return G * (C / 6) ** (b / (a + b))
    out["Hoffmann et al. 2022 approach-3 fit"] = n3(406.4, 0.34, 410.7, 0.28)
    out["Besiroglu et al. 2024 refit"] = n3(482.01, 0.3478, 2085.43, 0.3658)
    # DeepSeek LLM (Bi et al. 2024): M_opt = 0.1715 C^0.5243 FLOPs per token, M ~ 6 x non-embedding parameters
    out["Bi et al. 2024 (DeepSeek LLM) fit"] = ("NE", 0.1715 * C ** 0.5243 / 6)
    return out


def main():
    pack = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(os.path.join(pack, "figs"), exist_ok=True)
    rows = load_rows(os.path.join(pack, "runs", "new.jsonl"))
    out = {}
    for prefix, name in SETTINGS.items():
        out[name] = analyse(rows, prefix)
    summary = dict(settings={}, n_runs=len([r for r in rows if r["tag"].startswith(tuple(SETTINGS))]),
                   n_runs_all=sum(1 for _ in open(os.path.join(pack, "runs", "new.jsonl"))))
    for name, (res, base) in out.items():
        summary["settings"][name] = dict(
            budgets=[dict(C=r["C"], N_star=r.get("N"), T_star=r.get("T"), tpp_all=r.get("tpp"), tpp_nonemb=r.get("tpp_ne"),
                          emb_share=r.get("emb_share"), d_star=r.get("d_star"), best_loss=(r["best"] or {}).get("loss"),
                          edge=(r["best"] or {}).get("edge"),
                          cells=[{k: c[k] for k in ("d", "P", "NE", "T", "steps", "lr", "loss", "n_lr", "lr_edge")} for c in r["cells"]])
                     for r in res],
            baselines=dict(base))
        print("==", name)
        for r in res:
            if r["best"] is None:
                print("C=%.0e no interior minimum" % r["C"]); continue
            print("C=%.0e N*=%.3g T*=%.3g tpp_all=%.2f tpp_nonemb=%s emb_share=%s d*=%.1f edge=%s loss*=%.4f widths=%d" %
                  (r["C"], r["N"], r["T"], r["tpp"], r["tpp_ne"] and "%.1f" % r["tpp_ne"], r["emb_share"] and "%.2f" % r["emb_share"],
                   r["d_star"], r["best"]["edge"], r["best"]["loss"], len(r["cells"])))
        for k, v in base.items():
            print("%-50s" % k, " ".join("C=%.0e tpp=%.1f +%.3f%s" % (x["C"], x["tpp"], x["excess"], "" if x["inside"] else "(edge)") for x in v))
    reused = os.path.join(pack, "runs", "reused_fits.json")
    if os.path.exists(reused):
        summary["reused_fits"] = json.load(open(reused))
    json.dump(summary, open(os.path.join(pack, "runs", "summary.json"), "w"), indent=1, default=float)
    plot(pack, out, summary)


def analyse(rows, prefix):
    cells = iso_cells(rows, prefix)
    budgets = sorted({c["C"] for c in cells})
    res = []
    for C in budgets:
        cc = [c for c in cells if c["C"] == C]
        b = best_size(cc)
        if b is None:
            res.append(dict(C=C, cells=cc, best=None)); continue
        N = b["N"]; T = C / 6 / N
        # same best model counted without input-embedding and output-head parameters
        d_star = 10 ** np.interp(math.log10(N), np.log10([c["P"] for c in sorted(cc, key=lambda c: c["P"])]),
                                 np.log10([c["d"] for c in sorted(cc, key=lambda c: c["P"])]))
        NE = N - 2 * V * d_star
        ok_ne = NE > 0 and not b["edge"]
        res.append(dict(C=C, cells=cc, best=b, N=N, T=T, tpp=T / N, tpp_ne=T / NE if ok_ne else None,
                        emb_share=1 - NE / N if ok_ne else None, d_star=float(d_star)))
    # baseline scores: loss above the parabola minimum when the rule sets the size (inside the swept range only)
    base = collections.defaultdict(list)
    for r in res:
        if r["best"] is None:
            continue
        a, b_, c_ = r["best"]["coef"]
        cs = sorted(r["cells"], key=lambda c: c["P"])
        for name, n in rule_sizes(r["C"]).items():
            if isinstance(n, tuple):   # size given in non-embedding parameters: convert along the width ladder
                ne_target = n[1]
                xs = [c["NE"] for c in cs]; ps = [c["P"] for c in cs]
                n = 10 ** np.interp(math.log10(max(ne_target, 1)), np.log10(xs), np.log10(ps), left=np.nan, right=np.nan) \
                    if xs[0] <= ne_target <= xs[-1] else (ps[0] if ne_target < xs[0] else ps[-1])
            x = math.log10(n)
            inside = cs[0]["P"] <= n <= cs[-1]["P"]
            if inside:
                # interpolate measured best losses in log N (linear between widths)
                loss = float(np.interp(x, np.log10([c["P"] for c in cs]), [c["loss"] for c in cs]))
            else:
                loss = cs[0]["loss"] if n < cs[0]["P"] else cs[-1]["loss"]
            base[name].append(dict(C=r["C"], N=n, tpp=r["C"] / 6 / n / n, excess=loss - r["best"]["loss"], inside=inside))
    return res, base


def plot(pack, out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    res16, _ = out["batch 16"]; res64, _ = out["batch 64"]
    allres = [("batch 16", r) for r in res16] + [("batch 64", r) for r in res64]
    cols = plt.cm.viridis(np.linspace(0.05, 0.9, len(allres)))
    for (name, r), col in zip(allres, cols):
        cs = sorted(r["cells"], key=lambda c: c["P"])
        mk = "o" if name == "batch 16" else "s"
        ax1.plot([c["P"] for c in cs], [c["loss"] for c in cs], mk, color=col, ms=3.2, mfc=col if mk == "o" else "none",
                 label="%.0e FLOPs, %s" % (r["C"], name))
        if r["best"]:
            a, b, c_ = r["best"]["coef"]
            xs = np.linspace(r["best"]["xlo"], r["best"]["xhi"], 50)
            ax1.plot(10 ** xs, a * xs * xs + b * xs + c_, "-" if mk == "o" else "--", color=col, lw=1)
            ax1.plot(r["N"], r["best"]["loss"], "*", color=col, ms=9, mec="k", mew=0.5)
    ax1.set_xscale("log"); ax1.set_xlabel("parameters N (all, incl. embeddings)"); ax1.set_ylabel("validation loss")
    ax1.set_title("(a) loss at fixed compute; star = best size", fontsize=8); ax1.legend(frameon=False, fontsize=5.5, ncol=1, loc="lower left")
    ax1.set_ylim(3.75, None)
    for name, res, mk in (("batch 16", res16, "*-"), ("batch 64", res64, "s-")):
        ok = [r for r in res if r["best"]]
        for r in ok:
            if r["best"]["edge"]:   # best size at the smallest width that fits in 10 s: the true ratio is at least this
                ax2.annotate("", xy=(r["C"], r["tpp"] * 1.6), xytext=(r["C"], r["tpp"]),
                             arrowprops=dict(arrowstyle="->", color="k", lw=0.8))
        ax2.plot([r["C"] for r in ok], [r["tpp"] for r in ok], mk, color="k", ms=7 if mk == "*-" else 4,
                 mfc="k" if mk == "*-" else "none", label="new runs, %s, all parameters" % name)
        ne = [r for r in ok if r["tpp_ne"]]
        ax2.plot([r["C"] for r in ne], [r["tpp_ne"] for r in ne], mk[0] + "--", color="0.55", ms=6 if mk == "*-" else 4,
                 mfc="0.55" if mk == "*-" else "none", label="same, %s, without embeddings" % name)
    for name, fam in (summary.get("reused_fits") or {}).items():
        ax2.plot(fam["C"], fam["tpp_all"], "-", lw=1.5, alpha=0.7, label="fit to reused runs: " + fam["label"])
    ax2.axhline(20, color="tab:red", ls=":", lw=1); ax2.text(8e11, 22, "20 (Hoffmann)", color="tab:red", fontsize=6.5)
    ax2.axhline(7.4, color="tab:blue", ls=":", lw=1); ax2.text(4e11, 5.2, "7.4 (Qiu, Muon at 4e18-5e19)", color="tab:blue", fontsize=6.5)
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_xlabel("compute C = 6 N T (FLOPs)")
    ax2.set_ylabel("best tokens per parameter")
    ax2.set_title("(b) best tokens per parameter", fontsize=8); ax2.legend(frameon=False, fontsize=5.5, loc="upper right")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    ax2.yaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 50, 100])); ax2.yaxis.set_minor_locator(NullLocator())
    ax2.yaxis.set_major_formatter(ScalarFormatter()); ax2.set_ylim(2.5, 600); ax2.set_xlim(7e9, 6e12)
    fig.tight_layout()
    fig.savefig(os.path.join(pack, "figs", "fig1_main.png"), dpi=170)


if __name__ == "__main__":
    main()
