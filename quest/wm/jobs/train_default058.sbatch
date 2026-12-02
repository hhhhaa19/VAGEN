#!/bin/bash
#SBATCH -A p53267
#SBATCH -p gengpu
#SBATCH --gres=gpu:h100:4
#SBATCH --constraint=quest13
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH -t 10:00:00
#SBATCH -J vagen-default058
#SBATCH -o /projects/p53267/vagen-wm/logs/%x_%j.log
# Reproduce the authors main default run: VAGEN 544ee90 + verl fcc52eaa, SGLang 0.5.8 / torch 2.9.1 / transformers 4.57.1, 4xH100 (authors used A100).
# Launcher defaults unchanged; only checkpoint retention is limited (does not affect training).
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
W=/projects/p53267/vagen-wm
cd $W/VAGEN-0904
echo "commit 544ee90 / verl fcc52eaa"
bash $W/run058.sh python -c "import torch,sglang,transformers,flash_attn;from sglang.srt.managers.io_struct import ContinueGenerationReqInput;print(\"versions\",torch.__version__,sglang.__version__,transformers.__version__,flash_attn.__version__,\"gpus\",torch.cuda.device_count())" || { echo "== ENV CHECK FAILED"; exit 1; }
EXPERIMENT_NAME=sokoban_default058_seed42 bash $W/run058.sh bash examples/train/sokoban/train_bi_level_gae_sr_qwen25vl3b.sh \
  trainer.max_actor_ckpt_to_keep=2 trainer.max_critic_ckpt_to_keep=1
rc=$?; echo "== EXIT CODE $rc"; exit $rc
