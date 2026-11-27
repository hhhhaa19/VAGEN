#!/bin/bash
#SBATCH -A p53316
#SBATCH -p gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=quest13
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 18:00:00
#SBATCH -J haotian-fa
#SBATCH -o /projects/p53316/Kris-Liu773/failure_analysis_20261127/logs/%x_%j.log
set -euo pipefail
ROOT=/projects/p53316/Kris-Liu773/failure_analysis_20261127
export STATE_ESTIMATION_REWARD=0.5 TRANSITION_PREDICTION_REWARD=0.5 STATE_REWARD_SCORE_BASE=0
export STATE_REWARD_SCORER=exact STATE_REWARD_AGGREGATION=episode_mean
export N_GPUS_PER_NODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
unset RAY_ADDRESS
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$ROOT/VAGEN-original"
bash /projects/p53316/run.sh env PYTHONPATH="$PWD/verl:$PWD" python experiments/failure_analysis/test_harness.py
failed=0
# Priority order is fixed before observing any final test outcomes.
for pair in ${FA_PAIRS:-newprompt:B newprompt:D1 newprompt:O main400:B main400:D1 main400:O main400:G main400:R a100_default:B}; do
  model=${pair%:*}; setting=${pair#*:}
  case "$model" in
    newprompt) repo="$ROOT/VAGEN-newprompt"; ckpt=/projects/p53316/hhhhaa19/checkpoints/newprompt_w5_step100/huggingface ;;
    main400) repo="$ROOT/VAGEN-original"; ckpt=/projects/p53316/hhhhaa19/VAGEN/exps/vagen-experiments/sokoban_bi_level_gae_paper_full_qwen25vl3b/verl_checkpoints/global_step_400/actor/huggingface ;;
    a100_default) repo="$ROOT/VAGEN-original"; ckpt=${FA_A100_CHECKPOINT:-/projects/p53316/hhhhaa19/checkpoints/a100_default_step401/huggingface} ;;
    *) exit 2 ;;
  esac
  case "$setting" in
    B) harness=BaselineHarness ;; D1) harness=D1Harness ;; O) harness=OracleHarness ;;
    G) harness=GenericHarness ;; R) harness=RepeatHarness ;; *) exit 2 ;;
  esac
  cd "$repo"
  val="$repo/examples/train/sokoban/val_sokoban_vision_sr_paper.yaml"
  if [ "$model" = a100_default ]; then val="$repo/experiments/failure_analysis/test_5turn.yaml"; fi
  out="$ROOT/results/$model/$setting/attempt_${SLURM_JOB_ID}"
  export FA_EPISODE_DIR="$out/episodes"
  export EXPERIMENT_NAME="fa_${model}_${setting}" EXPERIMENT_DIR="$out"
  export RAY_TMPDIR="/tmp/haotian-fa-${SLURM_JOB_ID}-${model}-${setting}"
  mkdir -p "$RAY_TMPDIR"
  bash /projects/p53316/run.sh env PYTHONPATH="$repo/verl:$repo" python experiments/failure_analysis/preflight.py prepare --out "$out" --config "$val" --checkpoint "$ckpt" --model "$model" --setting "$setting"
  date
  echo "START $model $setting"
  if bash /projects/p53316/run.sh bash examples/train/sokoban/train_bi_level_gae_sr_qwen25vl3b.sh \
    data.train_files="$repo/examples/train/sokoban/train_sokoban_vision_sr_paper.yaml" \
    data.val_files="$val" data.dataloader_num_workers=2 \
    actor_rollout_ref.model.path="$ckpt" \
    trainer.harness="vagen.harness.failure_analysis:$harness" \
    trainer.val_only=True trainer.val_before_train=True trainer.resume_mode=disable \
    trainer.logger='[console]' trainer.save_best_actor=False \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    ray_kwargs.ray_init.num_cpus=8 \
    actor_rollout_ref.rollout.agent.num_workers=4 \
    reward.num_workers=2; then
    if ! bash /projects/p53316/run.sh env PYTHONPATH="$repo/verl:$repo" python experiments/failure_analysis/preflight.py check --out "$out" --config "$val"; then
      echo "FAILED LOG INTEGRITY $model $setting"; failed=1
    fi
  else
    echo "FAILED EVALUATION $model $setting"
    # Stop on runtime failure: do not burn the allocation repeating one broken setup.
    exit 1
  fi
  date
done
echo "ALL REQUESTED EVALUATIONS FINISHED; integrity_failure=$failed"
exit "$failed"
