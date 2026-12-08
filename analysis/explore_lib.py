import json
D = {"d": 128, "layers": 4, "heads": 4, "ff_mult": 2.6666666666666665, "qk_norm": 1, "res_alpha": 0.0, "init_std": 0.02, "unigram_logit": 0, "pad_vocab": 0, "seq": 256, "batch": 16, "steps": 500, "lr": 0.01, "emb_lr": None, "head_lr": None, "norm_lr": None, "wd": 0.0, "momentum": 0.95, "nesterov": 1, "mom_warmup": 0.0, "muon_scale": "max", "muon_mult": 1.0, "zloss": 0.0, "sched": "cos", "warmup": 0.05, "warmup_steps": -1, "warmup_on": "all", "decay": 0.2, "decay_shape": "linear", "min_lr_frac": 0.0, "autocast": "none", "accum": 1, "seq_start": 0, "seq_warm": 0.0, "seq_cycles": 8, "seq_ramp": "geo", "contig": 0, "unique_tokens": 0, "unique_offset": 0, "repeat_shift": 0, "init": "", "skip_batches": 0, "eval_tokens": 131072, "eval_seq": 0, "facts": 0, "facts_per_bin": 64, "facts_kmax": 16, "facts_start": 0.0, "facts_end": 1.0, "seed": 0, "data": "fineweb_v1024"}
FREE = ("d", "layers", "heads", "steps", "lr")
def load(idx, fix, free_extra=()):
    out = []
    for l in open(idx):
        r = json.loads(l)
        if r.get("diverged") or r.get("val_loss") is None: continue
        k = dict(D); k.update(r["kd"])
        ok = True
        for a, v in D.items():
            if a in FREE or a in free_extra: continue
            want = fix.get(a, v)
            if k[a] != want: ok = False; break
        if ok: out.append((k, r))
    return out
