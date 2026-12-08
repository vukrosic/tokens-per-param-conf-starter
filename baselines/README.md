# Baselines: rules for choosing model size at a fixed compute budget

Score on this pack's test: loss above the best loss of the IsoFLOP curve when the rule sets the model size
(parameters counted with embeddings and output head; the measured best losses are interpolated in log N between
widths). Lower is better; 0 means the rule picks the best size. Budgets 1e10, 3e10, 1e11 FLOPs (batch 16) and 1e11
FLOPs (batch 64); the 3e11 batch-64 curve is left out because its best sits at the smallest width. Numbers come from
`runs/summary.json` (`python3 analysis/isoflop.py .`).

| # | Rule | Source | Tokens per parameter it picks here | Mean loss above best (4 curves) | Worst curve |
|---|---|---|---|---|---|
| 1 | 20 tokens per parameter | Hoffmann et al. 2022 (arXiv:2203.15556) | 20 | 0.081 | 0.100 |
| 2 | 7.4 tokens per parameter, measured for Muon | Qiu et al. 2025 (arXiv:2512.05620) | 7.4 | 0.015 | 0.035 |
| 3 | Approach-3 loss fit, N* = G (C/6)^0.45 | Hoffmann et al. 2022 (arXiv:2203.15556) | 4.3-5.4 | 0.012 | 0.018 |
| 4 | Corrected approach-3 fit | Besiroglu et al. 2024 (arXiv:2404.10102) | 39-41 | 0.13 | 0.23 |
| 5 | Model-scale fit in non-embedding FLOPs, M = 0.1715 C^0.5243 | Bi et al. 2024, DeepSeek LLM (arXiv:2401.02954) | 1.5-3.4 | 0.052 | 0.141 |
| | best size from this pack's own IsoFLOP parabola (reference) | this pack | 4.5-8.0 | 0 | 0 |

Rules 1 and 4 pick models too small (too many tokens per parameter) by 2.5-9x; rule 5 counts non-embedding parameters
and picks models too large at 1e10 FLOPs, where embeddings are 89% of the best model. Rules 2 and 3 land within 0.035
of the best on every curve; the gap between them (0.003) is too small to rank them with one run per cell.

How each rule is turned into a size: rules 1 and 2 set N = sqrt(C / (6 r)); rules 3 and 4 use
N* = G (C/6)^(b/(a+b)) with G = (aA/(bB))^(1/(a+b)) and the published constants; rule 5 gives non-embedding
parameters, mapped to all parameters along the width ladder. Code: `rule_sizes()` in `analysis/isoflop.py`.
