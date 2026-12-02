#!/bin/bash
#SBATCH -A p53267
#SBATCH -p gengpu
#SBATCH --gres=gpu:4
#SBATCH --constraint="quest12|quest13"
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH -t 05:00:00
#SBATCH -J vagen-wm-prompt
#SBATCH -o /projects/p53267/vagen-wm/logs/%x_%j.log
# E6: identical to E5 (train_wm_up) except training prompt = VAGEN-prompt (prediction rules)
#   - weight 0.5 -> 5 for both state estimation and transition prediction (10x)
#   - score_base 0 -> 0.45, so a constant description that ignores the image earns ~0
#   - exact (rule-based) scorer instead of the LLM judge, so the reward cannot be gamed
#     with wording the judge misreads, and no judge server is needed
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /projects/p53267/vagen-wm/VAGEN-prompt
echo commit 3f4c4f8 copy
export STATE_ESTIMATION_REWARD=${WM_W:-5} TRANSITION_PREDICTION_REWARD=${WM_W:-5}
export STATE_REWARD_SCORE_BASE=${WM_BASE:-0.45}
export STATE_REWARD_SCORER=exact
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-sokoban_wm_w5_base045_exact_newprompt_qwen25vl3b}
D=examples/train/sokoban
VAGEN_ROOT=/projects/p53267/vagen-wm/VAGEN-prompt bash /projects/p53267/vagen-wm/run.sh bash $D/train_bi_level_gae_sr_qwen25vl3b.sh \
  data.train_files=$PWD/$D/train_sokoban_vision_sr_paper.yaml \
  data.val_files=$PWD/$D/val_sokoban_vision_sr_paper.yaml \
  actor_rollout_ref.rollout.temperature=0.7 \
  actor_rollout_ref.rollout.top_p=0.95 \
  algorithm.use_kl_in_reward=True \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  algorithm.kl_ctrl.kl_coef=0.001 \
  trainer.max_actor_ckpt_to_keep=null trainer.save_best_actor=false \
  trainer.total_training_steps=200 trainer.save_freq=100
rc=$?; echo "== EXIT CODE $rc"; exit $rc
