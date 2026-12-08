# Small Muon Models Train Best on About Six Tokens per Parameter

## Abstract

Small language models trained with Muon reach their lowest loss at a fixed compute budget when they see roughly six training tokens per parameter, far fewer than the popular rule of twenty. Qiu et al. (2025) measured one such ratio for Muon in models with hundreds of millions of parameters, pooled over three budgets. They did not test small models, where the input embedding and output head hold most of the parameters, nor whether the ratio moves with compute. We train ladders of model widths at several fixed budgets, from thousands to hundreds of thousands of parameters, and find the best size on each curve. Choosing size by the rule of twenty costs up to 0.10 in loss, while Qiu's Muon ratio and Hoffmann's fitted law stay close to the best. Counting parameters without embeddings makes the best ratio several times larger. Loss-law fits to existing size ladders disagree wildly, because those runs never reach their optimum. All runs are on a laptop CPU below a million parameters; no GPU check has been run.

![](figs/fig1_main.png)

**Figure 1.** On every curve with an interior best, the best model trains on 4.5-8 tokens per parameter, near Qiu et al.'s 7.4 for Muon and below the rule of 20. (a) Validation loss against model size N (all parameters, embeddings included) at fixed compute C = 6 N T, where T is training tokens. Each point is the best of 3-6 learning rates; lines are parabolas in log N; stars mark the best size. Circles: batch 16; squares: batch 64. (b) Best tokens per parameter T/N against compute. Black: all parameters counted; grey: the same models counted without input embedding and output head. The arrow marks a curve whose best sits at the smallest width tested, so the true ratio is at least that value. Coloured lines are loss-law fits to size ladders from earlier packs that reach their own optimum.

## 1 Introduction

A compute budget C can buy a large model trained on few tokens or a small model trained on many. Hoffmann et al. (2022) found that the best split keeps the ratio of training tokens to parameters near 20, and that number now sets model size in many small experiments. For example, at 3e10 FLOPs the rule of 20 picks a 16-thousand-parameter model trained on 320 thousand tokens.

Muon (Jordan et al., 2024; Liu et al., 2025) changes the optimizer for the matrices of a transformer, and Qiu et al. (2025) report that it moves the best ratio to 7.4 at 4e18-5e19 FLOPs. Small-scale studies run six to nine orders of magnitude below that, with vocabularies so small that embeddings are most of the model. Nobody has measured where the best ratio sits there, whether it drifts with compute, or how much it depends on whether embeddings count.

We measure at fixed compute what tokens-per-parameter ratio gives the lowest loss under Muon from 9 thousand to 0.66 million parameters. We find:

1. **The best ratio is 4.5-8 tokens per parameter.** On all four curves with an interior best (1e10-1e11 FLOPs, batch 16 and 64), close to Qiu et al.'s 7.4 at 1e19 (Section 3.1, Figure 1).
2. **Counting parameters without embeddings multiplies the ratio by 4.7-9.** Embeddings are 78-89% of the best models, so the non-embedding ratio is 20-73 (Section 3.2, Figure 1b).
3. **Published rules differ by up to 0.23 in loss.** Qiu's 7.4 and Hoffmann's approach-3 fit stay within 0.035 of the best size; the rule of 20 costs 0.04-0.10 (Section 3.3, Figure 2).
4. **Existing size ladders cannot answer the question.** Fits to 262 lr-tuned cells from 8 earlier ladders give best ratios from 1.7 to 171,000, because their runs sit at 0.01-5 tokens per parameter (Section 3.4, Figure 3).

Who it is for: anyone choosing model sizes for small Muon experiments, or fitting scaling laws from runs at one tokens-per-parameter value.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains. Text is FineWeb-Edu (Penedo et al., 2024) with a BPE vocabulary of 1,024 tokens. Cosine learning-rate schedule with 5% warmup.

**IsoFLOP ladders.** We follow Hoffmann et al.'s approach 2. For each budget C we fix 2 layers, a 64-token window and the batch size (16 or 64 sequences), vary the width from 4 to 128 (9,116 to 664,320 parameters N, embeddings and head included), and set the number of steps so that 6 N T = C. Each width gets 3-6 learning rates spaced by sqrt(2) around a reference value; we keep the best. Runs whose best learning rate sat at the top of the sweep got two higher rates. Validation loss is measured on the same 8,192 held-out tokens for every run.

**Best size.** A parabola in log N through the lowest point and up to two neighbours on each side gives the best size N* and its loss; the best ratio is T*/N* = C / (6 N*^2). The non-embedding count subtracts 2 x 1,024 x width.

**Runs.** 143 new runs on a laptop CPU, 1-10 seconds each; the 11 runs that took longer than 10 seconds are left out, leaving 132. Before the IsoFLOP runs we froze a prediction from the reused fits (Appendix B). The reused rows are 3,705 runs from five earlier packs.

## 3 Results

### 3.1 The best ratio is 4.5 to 8 tokens per parameter

| budget (FLOPs) | batch | widths | best size N* | best tokens per parameter | without embeddings | best loss |
|---|---|---|---|---|---|---|
| 1e10 | 16 | 6 | 14,400 | 8.0 | 73 | 5.243 |
| 3e10 | 16 | 8 | 29,000 | 6.0 | 45 | 4.890 |
| 1e11 | 16 | 8 | 60,900 | 4.5 | 20 | 4.612 |
| 1e11 | 64 | 5 | 53,100 | 5.9 | 28 | 4.678 |
| 3e11 | 64 | 5 | at most 63,100 (edge) | at least 12.6 | | 4.454 |

Every batch-16 curve and the 1e11 batch-64 curve has a clear interior best (Figure 1a). The best ratio is 8.0, 6.0 and 4.5 at batch 16; it falls by 1.8x per decade of compute over this range. At batch 64 and 1e11 it is 5.9, 1.3x the batch-16 value at the same budget. At 3e11 the batch-64 curve is still falling at width 24, the smallest width whose runs fit in 10 seconds, so the best ratio there is at least 12.6. All four interior values lie within a factor 1.6 of Qiu et al.'s 7.4, measured eight to nine orders of magnitude higher in compute.

### 3.2 Counting without embeddings multiplies the ratio by 4.7 to 9

With a 1,024-token vocabulary, the input embedding and output head hold 2,048 parameters per unit of width, which is 78-89% of each best model. Counted without them, the same best models train on 73, 45 and 20 tokens per parameter at batch 16 and 28 at batch 64 (grey in Figure 1b). The non-embedding ratio falls 3.6x per decade, twice as fast as the all-parameter ratio, because the embedding share shrinks as the best model grows. A rule quoted in non-embedding parameters, such as DeepSeek's (Bi et al., 2024), therefore picks models that are too large at the smallest budget (Section 3.3).

### 3.3 Published rules for choosing size

![](figs/fig2_rules.png)

**Figure 2.** Qiu et al.'s Muon ratio and Hoffmann et al.'s loss fit pick near-best sizes on every curve; the rule of 20 and the Besiroglu refit pick models that are too small. Bars: loss above the best size when the rule sets N, for each interior IsoFLOP curve.

| rule | source | tokens per parameter it picks | mean loss above best | worst curve |
|---|---|---|---|---|
| 20 tokens per parameter | Hoffmann et al. 2022 | 20 | 0.081 | 0.100 |
| 7.4 tokens per parameter (Muon) | Qiu et al. 2025 | 7.4 | 0.015 | 0.035 |
| approach-3 loss fit | Hoffmann et al. 2022 | 4.3-5.4 | 0.012 | 0.018 |
| corrected approach-3 fit | Besiroglu et al. 2024 | 39-41 | 0.13 | 0.23 |
| non-embedding fit | Bi et al. 2024 | 1.5-3.4 | 0.052 | 0.141 |

Two rules tie within 0.003: Hoffmann et al.'s approach-3 fit, whose ratio grows slowly with compute (4.3 at 1e10, 5.4 at 1e11), and Qiu et al.'s fixed 7.4. The rule of 20 costs 0.04-0.10 loss. The Besiroglu et al. refit predicts about 40 tokens per parameter here and is worst. DeepSeek's fit counts non-embedding parameters and costs 0.14 at 1e10 FLOPs but only 0.006-0.014 at 1e11.

### 3.4 Existing size ladders cannot answer the question

![](figs/fig3_reused.png)

**Figure 3.** Most earlier size ladders never reach their own best ratio, so loss-law fits to them extrapolate. Bars: tokens-per-parameter range that each ladder's lr-tuned runs cover; diamonds: best ratio from an approach-3 fit to that ladder (black if inside its own range, red if outside). Green band: the IsoFLOP result.

We collected every run in five earlier packs that differs from the testbed defaults only in width, depth, steps and learning rate, kept the best learning rate per cell, and fitted L = E + A N^-a + B T^-b to each of 8 settings (Hoffmann's approach 3, Huber loss on log L). The fitted best ratios range from 1.7 to 171,000. Six of the eight ladders cover only 0.01-5 tokens per parameter, below their fitted optimum, and their exponents hit the fit bounds. The two ladders that cross their own optimum give 6 (batch 16, 64 cells, fit error 0.022) and 14 (WSD schedule, 13 cells), the first inside the IsoFLOP range. A ladder built by varying width and steps freely is not enough; the budget has to be fixed and the size varied around the best.

## 4 Related work

**Closest paper.** Qiu et al. (2025) fit compute-optimal model sizes for Muon and Adam on FineWeb at 4e18-5e19 FLOPs with Hoffmann's approach 2 and report one pooled ratio per optimizer (7.4 for Muon, 9.6 for Adam). We measure the same quantity at 1e10-3e11 FLOPs, at each budget separately, with and without embeddings, and score five size rules against it.

**Compute-optimal scaling.** Hoffmann et al. (2022) introduced the IsoFLOP and parametric approaches and the ratio of 20. Besiroglu et al. (2024) refit their parametric law and report a different optimum. Porian et al. (2024) and Pearce and Song (2024) trace the gap between Kaplan and Chinchilla optima to embedding counting, warmup and small-scale tuning; our Section 3.2 measures how large the embedding effect is when embeddings are most of the model. Bi et al. (2024) fit model scale in non-embedding FLOPs per token.

**Muon at scale.** Jordan et al. (2024) introduced Muon; Liu et al. (2025) scaled it to large language models and report better compute efficiency than Adam-type baselines.

## 5 Limits and open questions

No GPU check has been run. The IsoFLOP grids stop at 0.66 million parameters and 3e11 FLOPs; the drift from 8.0 to 4.5 could reverse at larger budgets, as the 3e11 batch-64 lower bound of 12.6 hints. All models have 2 layers, one dataset and a 1,024-token vocabulary, so embeddings dominate more than in larger models. Each cell is one run with 8,192 evaluation tokens; losses are paired across widths on the same tokens, but differences below about 0.01 are not resolved. Open questions, each with a command and a pass bar, are in direction/IDEAS.md.

## References

- Bi, X., Chen, D., Chen, G., Chen, S., Dai, D., Deng, C., et al. DeepSeek LLM: Scaling open-source language models with longtermism. arXiv:2401.02954, 2024.
- Besiroglu, T., Erdil, E., Barnett, M., and You, J. Chinchilla scaling: A replication attempt. arXiv:2404.10102, 2024.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
- Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al. Training compute-optimal large language models. arXiv:2203.15556, 2022.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Pearce, T. and Song, J. Reconciling Kaplan and Chinchilla scaling laws. arXiv:2406.12907, 2024.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Porian, T., Wortsman, M., Jitsev, J., Schmidt, L., and Carmon, Y. Resolving discrepancies in compute-optimal scaling of language models. arXiv:2406.19146, 2024.
- Qiu, S., Chen, Z., Phan, H., Lei, Q., and Wilson, A. G. Hyperparameter transfer enables consistent gains of matrix-preconditioned optimizers across scales. arXiv:2512.05620, 2025.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.

## Appendix A. Run commands

```text
python3 analysis/run_grid.py runs/grids/iso.jsonl  runs/new.jsonl --procs 2 --threads 2   # batch 16, 72 runs
python3 analysis/run_grid.py runs/grids/iso2.jsonl runs/new.jsonl --procs 1 --threads 2   # widths 4 and 12, 20 runs
python3 analysis/run_grid.py runs/grids/b64a.jsonl runs/new.jsonl --procs 2 --threads 2   # batch 64, 33 runs
python3 analysis/run_grid.py runs/grids/lrx.jsonl  runs/new.jsonl --procs 2 --threads 2   # higher lrs, 18 runs
python3 analysis/reused.py .      # fits to reused ladders
python3 analysis/isoflop.py .     # best sizes, rule scores, Figure 1
python3 analysis/extra_figs.py .  # Figures 2 and 3
./reproduce.sh                    # 8 runs of the 3e10 curve, each loss checked
```

## Appendix B. Frozen prediction

Written before the IsoFLOP runs from fits to the reused ladders (runs/prereg/iso_prediction.md, sha256 66b681a2...). (1) Interior best size at 1e10, 3e10 and 1e11 FLOPs: held. (2) Best ratio between 2 and 15 at each budget: held (8.0, 6.0, 4.5). (3) The ratio rises with compute by less than 2x per decade: missed, it fell 1.8x per decade.
