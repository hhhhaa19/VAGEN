# World-model and reproduction experiments (Quest, Nov 2026)

These are the scripts behind the world-model diagnosis and the reproduction of the authors' default setup. The job scripts are copied as they were run, so their paths point at the Quest directories `/projects/p53267/vagen-wm` and `/projects/p53316`.

## Files

| File | What it is |
|---|---|
| `run.sh` | Runs a command in the sglang 0.5.13 container with our venv (`/projects/p53316/envs/vagen-sglang`). `VAGEN_ROOT` picks the code tree. |
| `run058.sh` | Same container, but with the authors' pinned stack (sglang 0.5.8, torch 2.9.1, transformers 4.57.1) and VAGEN `544ee90`. |
| `jobs/install_sglang058.sh` | Builds the venv that `run058.sh` uses. |
| `jobs/train_wm_up.sbatch` | E5: world-model weight 0.5 → 5, score base 0.45, exact scorer, original prompt. |
| `jobs/train_wm_prompt.sbatch` | E6: E5 plus the prediction rules in the prompt. |
| `jobs/eval_prompt.sbatch` | Evaluates existing checkpoints with the new prompt at test time only. |
| `jobs/train_default058.sbatch` | Authors' default setup on H100, authors' stack. |
| `jobs/a100check.sbatch`, `jobs/a100full.sbatch` | Authors' default setup on A100, authors' stack (short check, then the full run). |
| `analysis/wm_floor.py` | Replays logged validation episodes and scores perception and prediction against the true state, next to simple baselines. |
| `analysis/e12.py` | E1/E2 on training rollouts: how large the world-model reward is next to the outcome reward, and whether better perception goes with success. |

## The prediction rules

E6 was trained from a copy of the code with three extra lines in `vagen/envs/sokoban/utils/prompt.py`. On this branch they are behind a switch and off by default:

```bash
export SOKOBAN_PREDICTION_RULES=1
```

With the switch off, every prompt format is byte-identical to `3f4c4f8`; with it on, it is byte-identical to the copy E6 used. Checkpoint `newprompt_w5_step100` must be evaluated with the switch on. The variable has to reach the processes that build prompts; Singularity passes the host environment through by default.

## Scoring a validation file

```bash
bash quest/wm/run.sh python quest/wm/analysis/wm_floor.py \
  examples/train/sokoban/val_sokoban_vision_sr_paper.yaml <validation/STEP.jsonl> <out.json>
```

Scoring does not read the prompt, so it works on any code tree. `summary.replay_matches_log` should be 1.0. The baselines are `best_constant` (one fixed sentence for every turn), `copy_own_perception` (prediction = the model's own perception) and `nothing_changes_true_state`.

## Results (256 validation levels, greedy, one run each)

| Run | Job | W&B | Result |
|---|---|---|---|
| Main, paper rewards, step 400 | earlier | `cs496_vagen/vagen-experiments` | success 0.49; perception 0.29, prediction 0.20 (fixed sentence ≈ 0.45 / 0.43); 82% of predictions are one template |
| E5, weight 5 | 9068868 | `05aashcx` | perception rises to 0.62–0.64; prediction ≈ 0.42, below copying its own perception (0.63); success drops to ≈ 0.2 |
| New prompt at test time only | 9278977 | console only | no change on step 400 (0.488) or E5 step 200 (0.238) |
| E6, weight 5 + rules | 9390269 | `qx6hyfqc` | step 100: success 0.44, perception 0.61, prediction 0.58 (copy own perception 0.584); degrades after step 140 |
| Default setup, H100, authors' stack | 9799324 | `j6n9zauv` | best 0.445 at step 160, then entropy rises to ≈ 1.9 and outputs break; cancelled |
| Default setup, A100, authors' stack | 3670858 | `624ovs9e` | peak 0.664 at step 340 (not saved); 0.602 at step 401; authors report ≈ 0.75 |

Jobs 9713672 and 9750676 failed on the environment (a missing `libcudart.so.12`, then `pkg_resources`); `run058.sh` and `install_sglang058.sh` include the fixes. The authors' script saves every 100 steps and validates every 20, which is why the A100 peak was not kept.
