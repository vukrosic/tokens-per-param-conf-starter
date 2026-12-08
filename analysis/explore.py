import json, collections, sys
IDX = sys.argv[1]
D = {"d": 128, "layers": 4, "heads": 4, "ff_mult": 2.6666666666666665, "qk_norm": 1, "res_alpha": 0.0, "init_std": 0.02, "unigram_logit": 0, "pad_vocab": 0, "seq": 256, "batch": 16, "steps": 500, "lr": 0.01, "emb_lr": None, "head_lr": None, "norm_lr": None, "wd": 0.0, "momentum": 0.95, "nesterov": 1, "mom_warmup": 0.0, "muon_scale": "max", "muon_mult": 1.0, "zloss": 0.0, "sched": "cos", "warmup": 0.05, "warmup_steps": -1, "warmup_on": "all", "decay": 0.2, "decay_shape": "linear", "min_lr_frac": 0.0, "autocast": "none", "accum": 1, "seq_start": 0, "seq_warm": 0.0, "seq_cycles": 8, "seq_ramp": "geo", "contig": 0, "unique_tokens": 0, "unique_offset": 0, "repeat_shift": 0, "init": "", "skip_batches": 0, "eval_tokens": 131072, "eval_seq": 0, "facts": 0, "facts_per_bin": 64, "facts_kmax": 16, "facts_start": 0.0, "facts_end": 1.0, "seed": 0, "data": "fineweb_v1024"}
FREE = ("d", "layers", "heads", "steps", "lr", "emb_lr", "head_lr")
groups = collections.defaultdict(list)
for l in open(IDX):
    r = json.loads(l)
    if r.get("diverged") or r.get("val_loss") is None: continue
    k = dict(D); k.update(r["kd"])
    if k["unique_tokens"] or k["facts"]: continue
    # head/emb lr only allowed if None (tied to lr)
    if k["emb_lr"] is not None or k["head_lr"] is not None: continue
    key = tuple((a, k[a]) for a in sorted(k) if a not in FREE)
    groups[key].append((k, r))
out = []
for key, rs in groups.items():
    models = {(k["d"], k["layers"], k["heads"]) for k, r in rs}
    steps = {k["steps"] for k, r in rs}
    cells = collections.defaultdict(set)
    for k, r in rs: cells[(k["d"], k["layers"], k["heads"], k["steps"])].add(k["lr"])
    lrcells = sum(1 for v in cells.values() if len(v) >= 3)
    if len(models) >= 3 and len(steps) >= 3:
        out.append((lrcells, len(models), len(steps), len(rs), {a: v for a, v in key if D.get(a) != v}, sorted(models)[:12], sorted(steps), sorted({r['src'].split('/')[0] for k, r in rs})))
out.sort(key=lambda x: (-x[0], -x[1]*x[2]))
for o in out[:25]: print(o, "\n")
