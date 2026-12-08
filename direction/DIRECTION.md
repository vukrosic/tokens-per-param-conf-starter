# Research direction

- Question (one sentence): At a fixed compute budget, how many training tokens per parameter give the lowest loss under Muon in small models, and does that number drift with compute or with how parameters are counted?
- One-sentence result: from 1e10 to 3e11 FLOPs (9k to 0.66M parameters) the best ratio is 4.5 to 8 tokens per parameter on every interior IsoFLOP curve, close to the 7.4 that Qiu et al. 2025 measured for Muon at 4e18-5e19 FLOPs, and the 20 tokens per parameter rule costs 0.04-0.10 loss.
- Findings (numbers, runs, how they were checked), all from `runs/summary.json`:
  1. Batch 16, IsoFLOP width ladders (2 layers, window 64, 3-6 learning rates per width): best tokens per parameter 8.0 at 1e10, 6.0 at 3e10, 4.5 at 1e11 FLOPs (all parameters counted). Batch 64: 5.9 at 1e11; at 3e11 the best sits at the smallest width that trains in 10 s, so the ratio is at least 12.6 there.
  2. Counted without the input embedding and output head, the same best models train on 73, 45 and 20 tokens per parameter (batch 16) and 28 (batch 64, 1e11): 4.7-9x more, because embeddings are 78-89% of the best model.
  3. Rules scored by loss above the best (baselines/README.md): Hoffmann's approach-3 fit 0.012 and Qiu's 7.4 ratio 0.015 on average; a fixed 20 ratio 0.081; DeepSeek's non-embedding fit 0.052; the Besiroglu refit 0.13.
  4. Reused size ladders (3,705 rows from five earlier packs, 262 lr-tuned cells in 8 settings): approach-3 fits give best ratios from 1.7 to 171,000, because their runs sit at 0.01-5 tokens per parameter; only the 2 ladders that reach their own optimum give stable answers (6 and 14).
  5. Frozen prediction (`runs/prereg/iso_prediction.md`, before the IsoFLOP runs): interior minimum at every batch-16 budget (hit), ratio between 2 and 15 (hit), rise with compute under 2x per decade (miss: it fell 1.8x per decade).
  - Checked by: `./reproduce.sh` reruns the 8 best-learning-rate runs of the 3e10 curve and matches every loss within 0.0001.
- Who it is for (one sentence): anyone running small Muon ladders who needs a model size per budget, or who fits scaling laws from runs at one tokens-per-parameter value.
- What is not shown yet: no GPU check has been run; no model above 0.66M parameters or budget above 3e11 FLOPs in the IsoFLOP grids; one dataset (FineWeb-Edu, 1,024-token vocabulary); one run per cell; 2-layer models only.
