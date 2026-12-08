#!/usr/bin/env python3
"""Standard analysis of one knob from run rows: best value per sweep, its trend with size and training length,
gain over the baseline setting, summary.json, three figures and the auto-filled parts of PAPER.md.

    python3 _tools/auto_analysis.py <pack>                 # reads <pack>/runs/spec.json
    python3 analysis/auto_analysis.py .                     # the same script, copied into a pack
    python3 analysis/auto_analysis.py . --write-grid 12     # also writes grid.jsonl (reproduce protocol)

runs/spec.json (written by make_starter.py, edit it):
  knob        flag the sweeps vary, e.g. "head_lr"
  value       python expression over the run's knobs giving the plotted value, e.g. "head_lr if head_lr else lr"
  label       axis words, e.g. "output-head learning rate"
  relative_to optional knob; best value is also reported divided by it (e.g. "lr")
  x_relative  true: plot value / relative_to on the x axis of Figure 1
  baseline    python expression over knobs plus `value`, true for the baseline arm, e.g. "abs(value - lr) < 1e-12"
  baseline_label  words for the baseline arm
  rows        run files relative to the pack (index rows or raw train.py rows)
  fix         {knob: [values]} keep only rows that match
  family_free knobs besides d/layers/heads allowed to differ inside the Figure 1 family (e.g. ["lr"])
  controls    knobs added to the trend fit as log regressors
  min_values  values per sweep (default 4)

A sweep = rows equal in every knob except `knob`. Best value: lowest loss, refined by a parabola in log value
through it and its two neighbours; a best at the sweep edge is marked and left out of the fits.
Outputs: runs/summary.json, figs/fig1_main.png (7.0 x 2.8 in, full width, bottom of page 1),
figs/fig2_length.png, figs/fig3_gain.png, and PAPER.md blocks between <!-- AUTO:x --> and <!-- /AUTO:x -->.
"""
import argparse, json, math, os, re, sys
from collections import defaultdict

import numpy as np

NON_KNOBS = {"tag", "out", "save", "facts_dump", "device", "threads", "band_cache", "curve_points", "eval_every",
             "diag", "diag_every", "eval_chunks", "weight_stats", "sync_every", "compile", "ns_dtype", "seed", "init"}
SIZE = ("d", "layers", "heads")


def knobs_of(r):
    k = r.get("knobs") or r.get("config") or {}
    k = {a: b for a, b in k.items() if a not in NON_KNOBS}
    if "data" in k:
        k["data"] = os.path.basename(os.path.normpath(str(k["data"])))
    return k


def load_rows(pack, spec):
    rows, seen = [], set()
    for f in spec.get("rows", ["runs/index_rows.jsonl", "runs/new.jsonl"]):
        p = os.path.join(pack, f)
        if not os.path.exists(p):
            continue
        for l in open(p):
            if not l.strip():
                continue
            r = json.loads(l)
            k = knobs_of(r)
            if not k:
                continue
            loss = r.get("val_loss")
            if loss is not None and not math.isfinite(loss):
                loss = None
            key = json.dumps(k, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(k=k, loss=loss, params=r.get("params"), tokens=r.get("tokens") or k.get("steps", 0) * k.get("batch", 0) * k.get("seq", 0),
                             wall=r.get("wall_s", r.get("seconds")), src=r.get("src", f), diverged=r.get("diverged", loss is None)))
    fix = spec.get("fix") or {}
    def ok(k):
        return all(any(_eq(k.get(a), v) for v in (vs if isinstance(vs, list) else [vs])) for a, vs in fix.items())
    return [r for r in rows if ok(r["k"]) and (r["params"] or 0) <= 2e7]


def _eq(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9 * max(1, abs(a), abs(b))
    return str(a) == str(b)


def ev(expr, k, **extra):
    env = {a: b for a, b in k.items()}
    env.update(extra)
    try:
        return eval(expr, {"__builtins__": {"abs": abs, "min": min, "max": max, "float": float}, "math": math}, env)
    except Exception:
        return None


def best_of(vals):
    """vals: sorted [(value, loss)], loss None = diverged. Returns (best, edge, i)."""
    fin = [(v, l) for v, l in vals if l is not None]
    i = min(range(len(fin)), key=lambda j: fin[j][1])
    v = fin[i][0]
    if i == 0 or i == len(fin) - 1:
        # an edge best next to a diverged run is still an interior best in practice
        allv = [x for x, _ in vals]
        j = allv.index(v)
        if (i == len(fin) - 1 and j < len(vals) - 1) or (i == 0 and j > 0):
            return v, None, i
        return v, "low" if i == 0 else "high", i
    (x0, y0), (x1, y1), (x2, y2) = [(math.log(fin[j][0]), fin[j][1]) for j in (i - 1, i, i + 1)]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
    if a <= 0:
        return v, None, i
    xs = min(max(-b / (2 * a), x0), x2)
    return math.exp(xs), None, i


def ols(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    if n <= p:
        return None
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    s2 = res @ res / (n - p)
    cov = s2 * np.linalg.pinv(X.T @ X)
    r2 = 1 - (res @ res) / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return dict(coef=[round(float(b), 4) for b in beta], se=[round(float(math.sqrt(max(c, 0))), 4) for c in np.diag(cov)],
                r2=round(float(r2), 3), n=int(n))


def analyse(pack, spec):
    knob = spec["knob"]
    vexpr = spec.get("value", knob)
    rows = load_rows(pack, spec)
    sweeps = defaultdict(list)
    for r in rows:
        key = tuple(sorted((a, json.dumps(b)) for a, b in r["k"].items() if a != knob))
        sweeps[key].append(r)
    out = []
    minv = spec.get("min_values", 4)
    for key, rs in sweeps.items():
        byv = {}
        for r in rs:
            v = ev(vexpr, r["k"])
            if v is None or v <= 0:
                continue
            old = byv.get(v)
            if old is None or (r["loss"] is not None and (old["loss"] is None or r["loss"] < old["loss"])):
                byv[v] = r
        vals = sorted((v, r["loss"]) for v, r in byv.items())
        if len([1 for _, l in vals if l is not None]) < minv:
            continue
        best, edge, _ = best_of(vals)
        lmin = min(l for _, l in vals if l is not None)
        k0 = rs[0]["k"]
        base = [r["loss"] for v, r in byv.items() if ev(spec.get("baseline", "False"), r["k"], value=v) and r["loss"] is not None]
        bl = min(base) if base else None
        rel = spec.get("relative_to")
        p0 = next((r["params"] for r in rs if r["params"]), None)
        out.append(dict(key=dict((a, json.loads(b)) for a, b in key), params=p0, tokens=rs[0]["tokens"], best=best, edge=edge,
                        best_rel=(best / k0[rel]) if rel and k0.get(rel) else None, loss_min=lmin, loss_base=bl,
                        gain=(bl - lmin) if bl is not None else None, n_values=len(vals),
                        curve=[(v, l) for v, l in vals], walls=[r["wall"] for r in byv.values()]))
    return rows, out


def setting_knobs(sw):
    vals = defaultdict(set)
    for s in sw:
        for a, b in s["key"].items():
            vals[a].add(json.dumps(b))
    return {a: len(v) for a, v in vals.items() if len(v) > 1}


def fits(sw, spec):
    inter = [s for s in sw if s["edge"] is None and s["params"] and s["tokens"]]
    res = {}
    for name, field in (("best", "best"), ("best_rel", "best_rel")):
        pts = [s for s in inter if s.get(field)]
        if len(pts) < 3:
            continue
        y = [math.log10(s[field]) for s in pts]
        lp = [math.log10(s["params"]) for s in pts]
        lt = [math.log10(s["tokens"]) for s in pts]
        f = {"vs_params": ols([[1, a] for a in lp], y), "vs_tokens": ols([[1, b] for b in lt], y),
             "vs_params_and_tokens": ols([[1, a, b] for a, b in zip(lp, lt)], y)}
        ctrl = [c for c in spec.get("controls", []) if all(isinstance(s["key"].get(c), (int, float)) and s["key"].get(c) > 0 for s in pts)]
        if ctrl:
            f["with_controls"] = dict(controls=ctrl, fit=ols([[1, a, b] + [math.log10(s["key"][c]) for c in ctrl]
                                                               for a, b, s in zip(lp, lt, pts)], y))
        res[name] = f
    g = [s for s in sw if s["gain"] is not None and s["params"]]
    if len(g) >= 3:
        f = ols([[1, math.log10(s["params"])] for s in g], [s["gain"] for s in g])
        if f:
            f["gain_at_20M"] = round(f["coef"][0] + f["coef"][1] * math.log10(2e7), 4)
        res["gain_vs_params"] = f
        res["gain_vs_tokens"] = ols([[1, math.log10(s["tokens"])] for s in g if s["tokens"]], [s["gain"] for s in g if s["tokens"]])
    return res


def family(sw, spec):
    free = set(SIZE) | set(spec.get("family_free", []))
    fam = defaultdict(list)
    for s in sw:
        fam[tuple(sorted((a, json.dumps(b)) for a, b in s["key"].items() if a not in free))].append(s)
    if not fam:
        return []
    def score(item):
        ss = item[1]
        return (len({s["params"] for s in ss}), sum(s["edge"] is None for s in ss))
    return sorted(max(fam.items(), key=score)[1], key=lambda s: s["params"] or 0)


def fmt_p(p):
    return f"{p / 1e6:.1f}M" if p >= 1e6 else f"{p / 1e3:.0f}k"


def figures(pack, spec, sw, fit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    figs = os.path.join(pack, "figs"); os.makedirs(figs, exist_ok=True)
    label = spec.get("label", spec["knob"])
    rel = spec.get("relative_to")
    use_rel = bool(spec.get("x_relative") and rel)
    yfield = "best_rel" if use_rel else "best"
    ylab = f"best {label} / {rel}" if use_rel else f"best {label}"
    fam = family(sw, spec)
    ps = [s["params"] for s in sw if s["params"]]
    norm = colors.LogNorm(vmin=min(ps), vmax=max(ps) * 1.5) if ps else None
    cmap = cm.get_cmap("viridis")
    # Figure 1
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    a = ax[0]
    for s in fam:
        div = s["key"].get(rel, 1) if use_rel else 1
        xs = [v / div for v, l in s["curve"] if l is not None]
        ys = [l - s["loss_min"] for v, l in s["curve"] if l is not None]
        a.plot(xs, ys, "-o", ms=3, lw=1.5, color=cmap(norm(s["params"])), label=fmt_p(s["params"]))
        bx = s[yfield] if s[yfield] else None
        if bx and s["edge"] is None:
            a.plot([bx], [0], "*", ms=9, color=cmap(norm(s["params"])), mec="black", mew=0.4, zorder=5)
    if spec.get("baseline_x") is not None:
        a.axvline(spec["baseline_x"], color="#888888", ls="--", lw=1)
    a.set_xscale("log"); a.set_ylim(-0.005, None)
    top = max([l - s["loss_min"] for s in fam for v, l in s["curve"] if l is not None] + [0.05])
    a.set_ylim(-0.003, min(top * 1.05, 0.25))
    a.set_xlabel(f"{label} / {rel}" if use_rel else label); a.set_ylabel("loss above the sweep's best")
    a.set_title("(a) one sweep per model size", fontsize=9, loc="left")
    a.legend(fontsize=7, frameon=False, title="parameters", title_fontsize=7, ncol=2)
    a = ax[1]
    inter = [s for s in sw if s["edge"] is None and s.get(yfield)]
    edge = [s for s in sw if s["edge"] is not None and s.get(yfield)]
    toks = [s["tokens"] for s in sw if s["tokens"]]
    tn = colors.LogNorm(vmin=min(toks), vmax=max(toks) * 1.5) if toks else None
    tcmap = cm.get_cmap("plasma")
    a.scatter([s["params"] for s in inter], [s[yfield] for s in inter], s=14, c=[tcmap(tn(s["tokens"])) for s in inter], edgecolors="none")
    if edge:
        a.scatter([s["params"] for s in edge], [s[yfield] for s in edge], s=14, facecolors="none", edgecolors="#999999", lw=0.6, label="best at sweep edge")
    f = fit.get(yfield, {}).get("vs_params")
    if f and inter:
        xs = np.array([min(s["params"] for s in inter), max(s["params"] for s in inter)])
        a.plot(xs, 10 ** (f["coef"][0] + f["coef"][1] * np.log10(xs)), "-", color="black", lw=1.5,
               label=f"slope {f['coef'][1]:+.2f} ± {f['se'][1]:.2f}")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("parameters"); a.set_ylabel(ylab)
    a.set_title("(b) best value against model size", fontsize=9, loc="left")
    a.legend(fontsize=7, frameon=False)
    if tn:
        sm = cm.ScalarMappable(norm=tn, cmap=tcmap); sm.set_array([])
        cb = fig.colorbar(sm, ax=a, pad=0.02); cb.set_label("training tokens", fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "fig1_main.png"), dpi=200); plt.close(fig)
    # Figure 2: best value vs training tokens, coloured by size
    fig, a = plt.subplots(figsize=(3.4, 2.6))
    a.scatter([s["tokens"] for s in inter], [s[yfield] for s in inter], s=14, c=[cmap(norm(s["params"])) for s in inter], edgecolors="none")
    f = fit.get(yfield, {}).get("vs_tokens")
    if f and inter:
        xs = np.array([min(s["tokens"] for s in inter), max(s["tokens"] for s in inter)])
        a.plot(xs, 10 ** (f["coef"][0] + f["coef"][1] * np.log10(xs)), "-", color="black", lw=1.2, label=f"slope {f['coef'][1]:+.2f} ± {f['se'][1]:.2f}")
        a.legend(fontsize=7, frameon=False)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("training tokens"); a.set_ylabel(ylab)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "fig2_length.png"), dpi=200); plt.close(fig)
    # Figure 3: gain over the baseline arm vs size
    g = [s for s in sw if s["gain"] is not None]
    if g:
        fig, a = plt.subplots(figsize=(3.4, 2.6))
        a.scatter([s["params"] for s in g], [s["gain"] for s in g], s=14, c=[tcmap(tn(s["tokens"])) for s in g], edgecolors="none")
        f = fit.get("gain_vs_params")
        if f:
            xs = np.array([min(s["params"] for s in g), 2e7])
            a.plot(xs, f["coef"][0] + f["coef"][1] * np.log10(xs), "--", color="black", lw=1.2, label=f"{f['coef'][1]:+.4f} per 10x parameters")
            a.legend(fontsize=7, frameon=False)
        a.axhline(0, color="#888888", lw=0.8)
        a.set_xscale("log"); a.set_xlabel("parameters"); a.set_ylabel(f"loss gain over {spec.get('baseline_label', 'baseline')}")
        fig.tight_layout(); fig.savefig(os.path.join(figs, "fig3_gain.png"), dpi=200); plt.close(fig)


def fill_paper(pack, spec, summ):
    p = os.path.join(pack, "PAPER.md")
    if not os.path.exists(p):
        return
    md = open(p).read()
    label = spec.get("label", spec["knob"])
    s = summ
    rng = lambda xs: f"{min(xs):,}-{max(xs):,}" if xs else "n/a"
    setup = (f"**Runs.** {s['n_rows']:,} runs, of which {s['n_rows_new']} are new for this paper; the rest come from earlier "
             f"small-scale studies on the same model, code and data. They form {s['n_sweeps']} sweeps of the {label} "
             f"(each with at least {spec.get('min_values', 4)} values and every other setting equal); {s['n_interior']} have their best "
             f"value inside the swept range. Models have {fmt_p(s['params_range'][0])}-{fmt_p(s['params_range'][1])} parameters "
             f"(widths {rng(s['widths'])}, {rng(s['layers'])} layers) and train on {s['tokens_range'][0] / 1e6:.2f}M-{s['tokens_range'][1] / 1e6:.2f}M tokens. "
             f"**Best value.** For each sweep we take the value with the lowest validation loss and refine it with a parabola in "
             f"log value through its two neighbours.")
    rows = ["| Parameters | Width | Layers | Sweeps | Median best | Median gain over " + spec.get("baseline_label", "baseline") + " |", "|---|---|---|---|---|---|"]
    for t in s["by_size"]:
        rows.append(f"| {t['params']:,} | {t['d']} | {t['layers']} | {t['n']} | {t['median_best']:.3g} | " +
                    (f"{t['median_gain']:.4f}" if t['median_gain'] is not None else "n/a") + " |")
    g = s["fits"].get("gain_vs_params")
    lim = (f"The gain over {spec.get('baseline_label', 'the baseline')} changes by {g['coef'][1]:+.4f} loss per 10x parameters "
           f"(fit over {g['n']} sweeps, {fmt_p(s['params_range'][0])}-{fmt_p(s['params_range'][1])} parameters); the line gives "
           f"{g['gain_at_20M']:+.4f} at 20M parameters. No run above 20M parameters and no GPU check.") if g else \
          "No run above 20M parameters and no GPU check."
    for name, txt in (("setup", setup), ("table", "\n".join(rows)), ("limits", lim)):
        md = re.sub(rf"(<!-- AUTO:{name} -->\n).*?(\n<!-- /AUTO:{name} -->)", lambda m: m.group(1) + txt + m.group(2), md, flags=re.S)
    open(p, "w").write(md)


def known_flags(pack):
    t = os.path.join(pack, "testbed", "train.py")
    return set(re.findall(r'add_argument\("--([a-z_0-9]+)"', open(t).read())) if os.path.exists(t) else set()


def write_grid(pack, spec, sw, n):
    flags = known_flags(pack)
    fam = family(sw, spec)
    rows = load_rows(pack, spec)
    knob, out = spec["knob"], []
    keys = {json.dumps(sorted(s["key"].items()), sort_keys=True) for s in fam}
    for r in rows:
        k = {a: b for a, b in r["k"].items()}
        key = json.dumps(sorted((a, b) for a, b in k.items() if a != knob), sort_keys=True)
        if key not in keys or r["loss"] is None or (r["wall"] or 0) > 10 or (flags and not set(k) <= flags | {"data"}):
            continue
        tag = f"d{k.get('d')}L{k.get('layers')}_s{k.get('steps')}_{knob}{k.get(knob)}"
        out.append(dict(tag=tag, args=k, expected_val_loss=r["loss"], src=r["src"], wall_s=r["wall"]))
    out.sort(key=lambda x: (x["wall_s"] or 0))
    out = out[:n]
    with open(os.path.join(pack, "grid.jsonl"), "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(f"grid.jsonl: {len(out)} rows (Figure 1 sweeps, each run <= 10 s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack"); ap.add_argument("--write-grid", type=int, default=0)
    a = ap.parse_args()
    pack = os.path.abspath(a.pack)
    spec = json.load(open(os.path.join(pack, "runs", "spec.json")))
    rows, sw = analyse(pack, spec)
    if not sw:
        sys.exit("no sweep with enough values; check runs/spec.json rows and fix")
    fit = fits(sw, spec)
    new = sum(1 for r in rows if ":" not in str(r["src"]))   # index rows carry file:line, fresh train.py rows do not
    bys = defaultdict(list)
    for s in sw:
        bys[(s["params"], s["key"].get("d"), s["key"].get("layers"))].append(s)
    yf = "best_rel" if spec.get("x_relative") and spec.get("relative_to") else "best"
    by_size = []
    for (p, d, L), ss in sorted(bys.items(), key=lambda x: x[0][0] or 0):
        ins = [s[yf] for s in ss if s["edge"] is None and s.get(yf)]
        gs = [s["gain"] for s in ss if s["gain"] is not None]
        if ins:
            by_size.append(dict(params=p, d=d, layers=L, n=len(ss), median_best=float(np.median(ins)),
                                median_gain=float(np.median(gs)) if gs else None))
    summ = dict(knob=spec["knob"], value=spec.get("value", spec["knob"]), n_rows=len(rows), n_rows_new=new,
                n_sweeps=len(sw), n_interior=sum(s["edge"] is None for s in sw), n_edge=sum(s["edge"] is not None for s in sw),
                params_range=[min(s["params"] for s in sw if s["params"]), max(s["params"] for s in sw if s["params"])],
                tokens_range=[min(s["tokens"] for s in sw), max(s["tokens"] for s in sw)],
                widths=sorted({s["key"].get("d") for s in sw if s["key"].get("d")}),
                layers=sorted({s["key"].get("layers") for s in sw if s["key"].get("layers")}),
                setting_knobs=setting_knobs(sw), fits=fit, by_size=by_size,
                gain=dict(n=sum(s["gain"] is not None for s in sw),
                          mean=float(np.mean([s["gain"] for s in sw if s["gain"] is not None])) if any(s["gain"] is not None for s in sw) else None,
                          median=float(np.median([s["gain"] for s in sw if s["gain"] is not None])) if any(s["gain"] is not None for s in sw) else None),
                figure1_family=[dict(params=s["params"], key=s["key"], best=s["best"], best_rel=s["best_rel"], edge=s["edge"]) for s in family(sw, spec)],
                sweeps=[{k: v for k, v in s.items() if k not in ("curve", "walls")} for s in sw])
    json.dump(summ, open(os.path.join(pack, "runs", "summary.json"), "w"), indent=1, default=float)
    figures(pack, spec, sw, fit)
    fill_paper(pack, spec, summ)
    if a.write_grid:
        write_grid(pack, spec, sw, a.write_grid)
    f = fit.get(yf, {})
    print(f"{len(rows)} rows, {len(sw)} sweeps ({summ['n_interior']} interior), params {summ['params_range']}, tokens {summ['tokens_range']}")
    for name in ("vs_params", "vs_tokens", "vs_params_and_tokens"):
        if f.get(name):
            print(f"  log10 {yf} {name}: coef {f[name]['coef']} se {f[name]['se']} r2 {f[name]['r2']} n {f[name]['n']}")
    if f.get("with_controls"):
        print(f"  with controls {f['with_controls']['controls']}: {f['with_controls']['fit']}")
    if fit.get("gain_vs_params"):
        print(f"  gain vs log10 params: {fit['gain_vs_params']}")
    print(f"  setting knobs varying across sweeps: {summ['setting_knobs']}")
    print("wrote runs/summary.json, figs/fig1_main.png, figs/fig2_length.png, figs/fig3_gain.png")


if __name__ == "__main__":
    main()
