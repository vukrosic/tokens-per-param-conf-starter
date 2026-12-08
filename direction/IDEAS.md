# Open questions

Each line can be started the same day on a laptop CPU. Grids follow the format of `runs/grids/iso.jsonl`; run with
`python3 analysis/run_grid.py <grid> runs/new.jsonl --procs 2 --threads 2`, then `python3 analysis/isoflop.py .`.

1. **Does the fall with compute continue?** Add a 3e11 batch-16 ladder (widths 16-96, steps from C / (6 N 1024)) on a machine where the width-16 runs fit in 10 s. Changes claim 1 if the best ratio at 3e11 drops below 3 or rises above 10.
2. **Close the 3e11 batch-64 curve.** Rerun width 16 at 3e11 (314 steps) on an idle machine. If its loss is below 4.454 the best ratio is above 14; if above, the curve has an interior best near 13.
3. **Depth.** Repeat the 3e10 ladder with 4 and 8 layers (`--layers 4`). Changes claim 1 if the best ratio moves outside 4-9 when depth carries the parameters instead of width.
4. **Vocabulary.** Prepare an 8,192-token vocabulary (`testbed/prepare_data.py --vocab 8192`) and redo 1e11. Embeddings then dominate even more; the prediction from claim 2 is that the all-parameter ratio falls and the non-embedding ratio rises.
5. **WSD instead of cosine.** Same 1e11 ladder with `--sched wsd --decay 0.2`. The reused WSD ladder gives 14; a ratio above 10 here would mean the schedule, not compute, sets the number.
6. **Fit from one ratio.** Take only the 1-tokens-per-parameter cells of the reused ladders, fit approach 3, and compare its predicted best ratio with 4.5-8. Measures how wrong a law fitted at one ratio is.
7. **Larger models within 20M parameters.** Budgets 1e13-1e14 FLOPs need more than 10 s per run on a CPU; a single GPU session would extend the curve by three decades.
