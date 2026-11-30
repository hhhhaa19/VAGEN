#!/bin/bash
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -J fa-replay-dev
#SBATCH -o replay-dev_%j.log
set -euo pipefail
ROOT=${FA_ROOT:?Set FA_ROOT}
RUN_SH=${FA_RUN_SH:?Set FA_RUN_SH}
DEV_ROOT=${FA_DEV_ROOT:?Set FA_DEV_ROOT to the directory containing dev evaluation runs}
cd "$ROOT/VAGEN-original"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash "$RUN_SH" env PYTHONPATH="$PWD/verl:$PWD" python experiments/failure_analysis/test_harness.py
for setting in B R; do
  bash "$RUN_SH" env PYTHONPATH="$PWD/verl:$PWD" python experiments/failure_analysis/replay_existing.py \
    --input "$DEV_ROOT/val_sokoban_vision_sr_paper_dev_${setting}/validation/0.jsonl" \
    --config examples/train/sokoban/val_sokoban_vision_sr_paper_dev.yaml \
    --setting "$setting" --out "$ROOT/dev_archive/$setting/episodes"
  bash "$RUN_SH" env PYTHONPATH="$PWD/verl:$PWD" python experiments/failure_analysis/analyze.py --run "$ROOT/dev_archive/$setting" --out "$ROOT/dev_archive/$setting/analysis"
done
