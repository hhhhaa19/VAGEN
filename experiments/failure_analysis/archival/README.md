# Full-log analysis and inspected implementation

These programs complement `../reproduce.py`. They retain the detailed research analysis and require the complete original raw archive. They do not manufacture model outputs from the derived public event archive.

- `analyze_formal.py`: enrich native replay records, audit the formal D1/O-full triggers and truth reminders, run the failure taxonomy, compare outcomes by seed, and check parity with the independent batch.
- `analyze_five_turn.py`: verify complete attempts and the three-turn prefix, analyze the five-turn supplement, and prepare mechanism cases.
- `diagnose_world_model.py`: compare model prediction with copying perception and privileged state persistence, with episode-cluster bootstrap intervals. Usage: `python .../diagnose_world_model.py --root <initial-run-root> --out <output-directory>`.
- `reconcile_wandb.py`: compare historical step-100 validation and independent baseline trajectories and confirm identical scoring conventions.
- `wm_floor.py`: the shared original relation scorer used for historical reconciliation. Requires the VAGEN environment.
- `formal_verify.py`: snapshot of the inspected team verification module, including the O-full implementation. It is evidence of inspected code, not a guarantee of the precise runtime commit for all historical runs. It is retained under its original module assumptions, not installed as a new entry point.

The first, second and fourth programs require `VAGEN_FA_RAW_ROOT` to point to an archive root with the following original layout:

```text
work/quest/final_runs/<model>/<setting>/attempt_<job>/
work/supplement_5turn/download/results/newprompt/<setting>/attempt_<job>/
work/ofull_team_20261129/download/<A_test|B_test>/<setting>/
work/ofull_team_20261129/native_replay/<A_test|B_test>/<setting>/episodes/
work/wandb_audit/qx6hyfqc/shared_eval_step100/
work/wandb_audit/qx6hyfqc/full_replay/
outputs/final_analysis/<model>/<setting>/
```

Full attempt folders contain original manifests, completion receipts, validation JSONL and native episode records. The W&B archive also contains `validation_metrics.json` and the historical scorer's outputs. The public repository does not contain the full raw log tree, historical screenshots, or model weights. Request those original files from the project contributors for a text-level or inference-level audit. A local raw archive is available to the contributing team; repository-only users can reproduce the structured replay checks through `../reproduce.py`.

Machine failure labels do not replace case review. Direct inspection can describe mechanisms more specifically than the priority label, including a late improvement in an episode labeled LOOP or unsupported action text in a solvable episode labeled SLOW.
