# Closest published work

Closest paper: Qiu et al. 2025 (arXiv:2512.05620, Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales): Hoffmann approach 2 on FineWeb at 4e18-5e19 FLOPs gives one compute-optimal tokens-per-parameter value for Muon, 7.4 (Adam 9.6), pooled over three budgets.

Gap this starter takes: the same question six to nine orders of magnitude lower in compute (1e10-3e11 FLOPs and 9k-0.66M parameters in new runs; reused size ladders reach 2e13 FLOPs), where embeddings are most of the parameters, and whether the best ratio drifts with compute and with how parameters are counted. Verdict: PARTLY KNOWN (Muon ratio known at 1e19 FLOPs as one number; no small-scale measurement and no drift test found).

## Other close papers

- Hoffmann et al. 2022 (arXiv:2203.15556): about 20 tokens per parameter, constant with compute, for Adam-trained models from 70M parameters up.
- Porian et al. 2024 (arXiv:2406.19146): output-head FLOPs, warmup length and tuning explain the Kaplan-Hoffmann gap; ratio near constant once fixed.
- Pearce and Song 2024 (arXiv:2406.12907): counting embedding parameters or not at small scale moves the fitted exponents.
- Besiroglu et al. 2024 (arXiv:2404.10102): refit of Hoffmann approach 3; ratio about 20.
- Liu et al. 2025 (arXiv:2502.16982): Muon reaches the Adam loss with about half the FLOPs at compute-optimal settings; no ratio fit.
- Magakyan et al. 2026 (arXiv:2606.04058): spectral scaling of Muon updates with size (77M-2.8B); no tokens-per-parameter fit.
