# Failure analysis for Sokoban self-verification

This directory contains the replay analysis, structured evidence, and reproducibility tools for the team's VAGEN self-verification study. The release separates the formal three-turn comparison from supporting baseline runs and post-hoc five-turn diagnostics.

## Reproduce the archived analysis

From the repository root, using Python 3.10 or later:

```bash
python experiments/failure_analysis/reproduce.py --out /tmp/vagen-fa-reproduced
```

No GPU, model weights, third-party Python packages, or network connection is needed for this command. It verifies archive hashes, replays transitions, computes exact shortest paths, checks failure categories and case references, compares outcomes by seed, checks formal triggers, and aggregates archived spatial scores. A successful run produces `reproduction_receipt.json` and `reproduced_results.json` in the chosen output directory.

The archive contains **22 groups and 5,632 episode evaluations on the same 256 maps**. These are repeated evaluations, not 5,632 independent tasks:

| Scope | Groups | Episode evaluations | Purpose |
| --- | ---: | ---: | --- |
| Initial independent evaluations | 9 | 2,304 | Checkpoint baselines and selected interventions |
| Five-turn follow-up | 3 | 768 | Baseline, D1, prediction-only oracle on checkpoint B |
| Formal team comparison | 10 | 2,560 | Two checkpoints and all five settings |

The earlier invalid checkpoint-C attempt is excluded. Historical training validation and development-set results are separate supporting analyses, not additional groups in this archive.

## Models and methods

Checkpoint **A** is the H100-trained `main400` model, step 400, world-model reward weight 0.5, original prompt, three evaluation turns. Checkpoint **B** is `newprompt_w5_step100`, step 100, spatially constrained prompt, world-model reward weight 5 with a constant-score subtraction, three evaluation turns. The `w5` in its name denotes reward weight, not the turn budget. Checkpoint **C** is `a100_default_step401`, trained on A100, evaluated as a supporting five-turn baseline after repairing its tied-output-weight loading configuration.

The baseline is also abbreviated **B** in setting names. A path such as `formal_B_test_B` means checkpoint B with the baseline setting.

| Setting | Intervention |
| --- | --- |
| B | No feedback |
| G | Generic reconsideration note after the first turn |
| R | Retry a proposed repetition of an ineffective action |
| D1 | Compare previous prediction with the current draft perception; retry on parseable disagreement |
| O-full / Ofull | Check prediction and perception against the simulator state; supply corrective state information |
| O-pred / O in the independent archive | Prediction-only oracle; different from O-full |

The final formal evaluation uses O-full. The independent initial and five-turn oracle is O-pred. Neither oracle is a guaranteed performance upper bound. Both depend on the model's response to privileged information.

## Main results

| Formal test setting | Checkpoint A | Checkpoint B |
| --- | ---: | ---: |
| Baseline | 125/256 | 125/256 |
| G | 125/256 | 125/256 |
| R | 125/256 | 125/256 |
| D1 | 125/256 | 125/256 |
| O-full | 125/256 | 125/256 |

Every formal setting solves the same 125 maps: zero rescued failures and zero lost successes in each within-checkpoint comparison. Equal outcomes here do not establish equivalence on other tasks or budgets.

Checkpoint B's actual D1 trajectories contain 295 comparable turns out of 306 post-first-turn opportunities. Prediction-error detection has TP=32, FP=0, FN=222, TN=41: recall is 12.6%. The separate shadow check on O-full trajectories is not the same measurement and must not be substituted into this table.

For checkpoint B, O-full produces 247 reminders, 13 accepted action-sequence changes, five improvements relative to the discarded draft, two instances of forward progress, and zero rescued episodes. It improves perception F1 in 24 reminders and fully corrects three previously incorrect perceptions. All three fully corrected cases retain their action.

At seed 10372, turn 2, the corrected perception still accompanies Left, which creates an irreversible deadlock. The draft already chose Left; this illustrates failure to correct an action, not an extra baseline success lost through feedback.

The five-turn B/D1/O-pred follow-up still solves 125/256 maps in every setting. Its three-turn prefixes match the earlier runs. Checkpoint C solves 150/256 with five turns; it is not a controlled comparison against the three-turn A/B rows, and its other intervention settings were not evaluated.

## Files and evidence

| Path under this directory | Contents |
| --- | --- |
| `data/manifest.json` | Group definitions, checksums, archive scope |
| `data/*.jsonl.gz` | Per-seed derived maps, accepted/submitted actions, parsed relations, scores and source hashes |
| `data/case_reviews.json` | 44 human-confirmed case records across three stages |
| `results/main_results.csv` | Formal outcome, feedback, perception and token totals |
| `results/paired_comparisons.json` | Seed-paired wins, rescues, losses and failure transitions |
| `results/detection_scope.csv` | Actual D1 versus hypothetical D1 on O-full trajectories |
| `results/accepted_action_changes.csv` | Accepted-action revisions, distinct from answer-string changes |
| `results/five_turn_results.csv` | Post-hoc turn-budget follow-up |
| `results/world_model_summary.json` and `world_model_turns.csv` | Prediction-versus-copy diagnostic and per-turn scores |
| `results/wandb_reconciliation.json` and `wandb_paired_episodes.csv` | Historical validation reconciliation and paired outcomes |
| `results/checkpoint_C_loading.json` | Configuration-only loading repair and excluded-attempt evidence |
| `analyze.py`, `compare.py`, `extended_analysis.py` | Exact replay, failure classification, paired and stratified analysis |
| `plot_case.py`, `plot_results.py` | Scientific figure generation from analysis outputs |
| `preflight.py`, `eval_single_h100.sbatch`, `test_5turn.yaml` | Independent single-GPU evaluation and manifest checks |
| `archival/` | Additional analysis programs and the inspected formal verification implementation |
| `configs/newprompt.patch` | Checkpoint B's prompt patch |

Raw inference traces and checkpoint weights are deliberately not bundled. The public event archive is a **derived representation**, not the original model transcript. It omits free-form model text and replaces unsupported answer strings with stable English identifiers. This preserves action equality and accepted directions without translating model output. Spatial F1 values were computed from original text before extraction; the offline command re-aggregates them, but does not independently redo the omitted text parsing. Original source SHA-256 values are retained for reconciliation with the full logs.

Case review used purposive, unblinded inspection. The contributor confirmed human review of the 44 existing judgments without changes. No reviewer names are published and no independent inter-rater agreement is claimed. The automatic taxonomy is separate from those case judgments.

## Definitions and limits

Failure labels use the following priority: SUCCESS; NO_ACTION when no accepted action occurs; DEADLOCK when exact search establishes that the goal is unreachable; LOOP for a repeated previously ineffective action; DRIFT for no net reduction in shortest distance; otherwise SLOW. A wall-adjacent box is not necessarily deadlocked. SLOW denotes remaining solvability and net progress, not a specific causal explanation.

A revision is compared with the discarded draft from the **same starting state**. A rescued episode instead compares the intervention's final outcome with the baseline on the **same initial map**. These are different units. Submitted answer-string changes may leave accepted actions unchanged.

Model B's baseline prediction F1 is 0.7122 versus 0.6855 for copying its perception. Historical W&B run `qx6hyfqc` at step 100 instead has 112/256 successes, perception F1 0.6111, prediction F1 0.5825, and copy F1 0.5836. The same scoring script reproduces both sets. Generated responses differ, including the first response on all 13 changed-outcome maps. The generation discrepancy remains unresolved; it must not be credited to self-verification or asserted to be caused by GPU type.

The formal manifests did not save a reliable runtime commit. The inspected source snapshot is archived, but it is not proof of an exact fully frozen runtime. Checkpoint, prompt, budget, decoding, setting and trajectory provenance must remain separate. The test maps have been reused in diagnostic work. The data do not prove that these models have no internal world model, that verification can never help, or that policy retraining is the only possible remedy.

## Regenerate from full raw logs or run inference

`archival/README.md` documents the optional full-log scripts and their inputs. They require the original archive and, for native environment replay or inference, the VAGEN environment. The standard-library command above is the supported self-contained verification path.

For the independent single-H100 launcher, explicitly set `FA_ROOT`, `FA_RUN_SH`, `FA_MAIN_CHECKPOINT`, `FA_NEWPROMPT_CHECKPOINT`, and `FA_A100_CHECKPOINT`. `FA_ROOT` must contain isolated `VAGEN-original` and `VAGEN-newprompt` checkouts; apply `configs/newprompt.patch` only to the latter. Supply the cluster account using `sbatch --account=...`. The launcher is inference-only and uses the prediction-only oracle. It is not the formal O-full evaluation launcher. No checkpoint weights, environment installation, or job submission occurs during offline reproduction.
