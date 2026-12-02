#!/bin/bash
#SBATCH -A p53267
#SBATCH -p gengpu
#SBATCH --gres=gpu:4
#SBATCH --constraint="quest12|quest13"
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH -t 02:00:00
#SBATCH -J vagen-eval-prompt
#SBATCH -o /projects/p53267/vagen-wm/logs/%x_%j.log
# Inference only: original vs new prediction prompt, on step400 (paper_full) and wm-up step200. Unseen paper val, sampling.
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
W=/projects/p53267/vagen-wm
export STATE_ESTIMATION_REWARD=0.5 TRANSITION_PREDICTION_REWARD=0.5 STATE_REWARD_SCORE_BASE=0 STATE_REWARD_SCORER=exact
D=examples/train/sokoban
C400=/projects/p53316/hhhhaa19/VAGEN/exps/vagen-experiments/sokoban_bi_level_gae_paper_full_qwen25vl3b/verl_checkpoints/global_step_400/actor/huggingface
C200=$W/VAGEN/exps/vagen-experiments/sokoban_wm_w5_base045_exact_qwen25vl3b/verl_checkpoints/global_step_200/actor/huggingface
SAMPLE="actor_rollout_ref.rollout.val_kwargs.do_sample=True actor_rollout_ref.rollout.val_kwargs.temperature=0.7 actor_rollout_ref.rollout.val_kwargs.top_p=0.95"
run() {
  name=$1; tree=$2; ckpt=$3
  echo "== RUN $name"
  cd $W/$tree
  VAGEN_ROOT=$W/$tree EXPERIMENT_NAME=evalprompt_$name bash $W/run.sh bash $D/train_bi_level_gae_sr_qwen25vl3b.sh \
    data.train_files=$PWD/$D/train_sokoban_vision_sr_paper.yaml \
    data.val_files=$PWD/$D/val_sokoban_vision_sr_paper.yaml \
    actor_rollout_ref.model.path=$ckpt \
    trainer.val_only=True trainer.val_before_train=True trainer.resume_mode=disable \
    trainer.logger="[console]" $SAMPLE
  echo "== RUN $name EXIT $?"
}
run s400_new  VAGEN-prompt $C400
run s200_new  VAGEN-prompt $C200
run s400_orig VAGEN        $C400
run s200_orig VAGEN        $C200
