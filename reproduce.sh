#!/bin/sh
# Main protocol: grid.jsonl (8 runs of 2-10 s each on a laptop CPU): the best-learning-rate run of each width at 3e10 FLOPs, batch 16; loss has its minimum near 28k parameters (width 12), 6 tokens per parameter.
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
