# Frozen prediction before the new IsoFLOP runs (2026-11-30, about 14:15 SGT)

Source: Hoffmann-style fits (L = E + A N^-a + B T^-b, N = all parameters) to lr-tuned cells of reused runs:
family C (batch 16, window 64, 1/L branches, 64 cells): best tokens per parameter 4.5 at C = 1.2e10, 5.9 at 3.6e10, 7.7 at 1.0e11 FLOPs;
family H (WSD ladder, 13 cells): 14 flat over 2e11-4e12 FLOPs.

Prediction for runs/grids/iso.jsonl (width ladder, 2 layers, batch 16, window 64, cosine, C = 6 N T with N = all parameters):
1. At each of C = 1e10, 3e10, 1e11 FLOPs, loss against model size has an interior minimum.
2. The best tokens per parameter (all parameters counted) lies between 2 and 15 at every budget.
3. It rises with compute by less than 2x per decade.
