<!-- starter-top:start -->
# Small Muon Models Train Best on About Six Tokens per Parameter

**Paper starter** · Training data: repeated text, tokens per parameter · no GPU needed · reproduce check: 8 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** At a fixed compute budget, how many training tokens per parameter give the lowest loss under Muon in small models, and does that number drift with compute or with how parameters are counted?

**Result:** From 1e10 to 3e11 FLOPs (9k to 0.66M parameters) the best ratio is 4.5 to 8 tokens per parameter on every interior IsoFLOP curve, close to the 7.4 that Qiu et al. 2025 measured for Muon at 4e18-5e19 FLOPs, and the 20 tokens per parameter rule costs 0.04-0.10 loss.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/tokens-per-param-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/tokens-per-param-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/tokens-per-param-conf-starter
cd tokens-per-param-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each line can be started the same day on a laptop CPU. Grids follow the format of `runs/grids/iso.jsonl`; run with
`python3 analysis/run_grid.py <grid> runs/new.jsonl --procs 2 --threads 2`, then `python3 analysis/isoflop.py .`.

**Does the fall with compute continue?** Add a 3e11 batch-16 ladder (widths 16-96, steps from C / (6 N 1024)) on a machine where the width-16 runs fit in 10 s. Changes claim 1 if the best ratio at 3e11 drops below 3 or rises above 10.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Small Muon Models Train Best on About Six Tokens per Parameter".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
A small-scale research setup for one paper. At a fixed compute budget C = 6 N T, it finds the model size N that gives
the lowest loss under Muon by training a ladder of widths at each budget (Hoffmann et al.'s IsoFLOP method). From 1e10
to 1e11 FLOPs (9k-0.66M parameters) the best ratio is 8.0, 6.0 and 4.5 tokens per parameter at batch 16 and 5.9 at
batch 64, close to the 7.4 that Qiu et al. 2025 measured for Muon at 4e18-5e19 FLOPs. The 20 tokens per parameter
rule costs 0.04-0.10 loss. Counting parameters without embeddings multiplies every ratio by 4.7-9. Approach-3 fits to
the size ladders of earlier packs disagree by five orders of magnitude, because those runs never reach their optimum.

**No GPU check yet.** All results are at 9k-0.66M parameters on a laptop CPU. Larger budgets are open question 7 in
`direction/IDEAS.md`.

| Path | What it is |
|---|---|
| `PAPER.md`, `PAPER.pdf`, `paper-conf/arxiv-source.tar.gz` | Paper source, the paper (two-column ICML preprint) and its arXiv source package. |
| `direction/` | The question and findings (`DIRECTION.md`), closest papers and verdict (`LITERATURE.md`), next questions with pass bars (`IDEAS.md`). |
| `baselines/` | The 5 published size rules (20 tokens per parameter, Qiu's 7.4 for Muon, Hoffmann's approach-3 fit, the Besiroglu refit, DeepSeek's fit) and their loss above the best. |
| `testbed/` | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices and Adam on embeddings, norms and head. |
| `runs/` | 143 new CPU runs (`new.jsonl`; the 11 over 10 s are left out, 132 used), the grids (`grids/`), the frozen prediction with sha256 (`prereg/`), 3,705 reused rows from five earlier packs (`index_rows.jsonl`) and their lr-tuned cells and fits (`reused_*.json*`), the summary (`summary.json`). |
| `analysis/` | Job runner (`run_grid.py`), IsoFLOP analysis, baseline scores and Figure 1 (`isoflop.py`), reused-ladder fits (`cells.py`, `fit_law.py`, `reused.py`), protocol check (`check_repro.py`). |
| `figs/` | Figure 1: loss against size at fixed compute, and the best tokens per parameter against compute. |
| `grid.jsonl`, `reproduce.sh` | The main protocol: the 8 best-learning-rate runs of the 3e10-FLOP curve, 1-5 s each. |

## Quick start

```bash
pip install -r requirements-train.txt
./reproduce.sh                  # builds data/fineweb_v1024 on first run, then 8 runs, about 30 s
python3 analysis/isoflop.py .   # IsoFLOP fits, baseline scores, Figure 1 (no training)
python3 analysis/reused.py .    # approach-3 fits to the reused ladders (no training)
```

Expected `reproduce.sh` output: validation loss at 3e10 FLOPs, batch 16, window 64, 2 layers. Width 12 wins.

| width | parameters | steps | tokens per parameter | loss |
|---|---|---|---|---|
| 4 | 9,116 | 570 | 64.0 | 5.1986 |
| 8 | 18,480 | 273 | 15.1 | 4.9298 |
| 12 | 28,116 | 174 | 6.3 | **4.8916** |
| 16 | 41,056 | 126 | 3.1 | 4.9233 |
| 24 | 63,120 | 78 | 1.3 | 5.0253 |
| 32 | 92,352 | 54 | 0.6 | 5.1657 |
| 48 | 153,888 | 32 | 0.2 | 5.3471 |
| 64 | 237,952 | 21 | 0.09 | 5.5812 |

## Build the paper

```bash
python3 paper/build_pdf.py "$PWD"       # PAPER.md -> PAPER.pdf + paper-conf/arxiv-source.tar.gz
```

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
