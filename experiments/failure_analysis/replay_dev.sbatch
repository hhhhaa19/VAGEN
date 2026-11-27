#!/bin/bash
#SBATCH -A p53316
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -J fa-replay-dev
#SBATCH -o /projects/p53316/Kris-Liu773/failure_analysis_20261127/logs/replay-dev_%j.log
set -euo pipefail
ROOT=/projects/p53316/Kris-Liu773/failure_analysis_20261127
cd "$ROOT/VAGEN-original"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash /projects/p53316/run.sh env PYTHONPATH="$PWD/verl:$PWD" python experiments/failure_analysis/test_harness.py
for setting in B R; do
  bash /projects/p53316/run.sh env PYTHONPATH="$PWD/verl:$PWD" python experiments/failure_analysis/replay_existing.py \
    --input "/projects/p53316/bowu2026-cpu/VAGEN/exps/verify-dev/smoke_rerun200/val_sokoban_vision_sr_paper_dev_${setting}/validation/0.jsonl" \
    --config examples/train/sokoban/val_sokoban_vision_sr_paper_dev.yaml \
    --setting "$setting" --out "$ROOT/dev_archive/$setting/episodes"
  bash /projects/p53316/run.sh env PYTHONPATH="$PWD/verl:$PWD" python experiments/failure_analysis/analyze.py --run "$ROOT/dev_archive/$setting" --out "$ROOT/dev_archive/$setting/analysis"
done
