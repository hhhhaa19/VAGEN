"""Manifest creation and completeness checks; no model inference."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import re
import struct
import time
import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "check"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--model")
    parser.add_argument("--setting")
    args = parser.parse_args()
    out = Path(args.out)
    config = yaml.safe_load(Path(args.config).read_text())["envs"][0]
    seeds = config["seed_list"]
    assert len(seeds) == len(set(seeds)) == 256
    if args.mode == "prepare":
        assert not (out / "manifest.json").exists(), "Refusing to overwrite an attempt"
        out.mkdir(parents=True, exist_ok=True)
        ckpt = Path(args.checkpoint)
        index = ckpt / "model.safetensors.index.json"
        weights = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
        for weight in weights:
            assert os.access(ckpt / weight, os.R_OK), f"Unreadable: {ckpt / weight}"
        model_config=json.loads((ckpt/'config.json').read_text())
        if model_config.get('tie_word_embeddings') is not True:
            names=set()
            for weight in weights:
                with (ckpt/weight).open('rb') as f:
                    length=struct.unpack('<Q',f.read(8))[0]
                    names.update(json.loads(f.read(length)))
            assert 'lm_head.weight' in names, 'No saved lm_head and top-level tie_word_embeddings is not true; refusing random output-head initialization'
        prompt = Path("vagen/envs/sokoban/utils/prompt.py")
        patched = prompt.read_text().count("AFTER all actions")
        assert patched == (2 if args.model == "newprompt" else 0), (args.model, patched)
        assert config["max_turns"] == (5 if args.model == "a100_default" else 3)
        assert config["config"]["strict_format"] is True
        versions = {}
        for package in ("torch", "transformers", "sglang", "ray", "gym", "gym-sokoban", "numpy"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        record = dict(
            started_at=time.time(), model=args.model, setting=args.setting,
            checkpoint=str(ckpt), weight_files=[dict(name=w, size=(ckpt/w).stat().st_size, mtime=(ckpt/w).stat().st_mtime) for w in weights],
            model_config_sha256=digest(ckpt/'config.json'),
            tie_word_embeddings=json.loads((ckpt/'config.json').read_text()).get('tie_word_embeddings'),
            code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            code_dirty=subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip(),
            config=str(Path(args.config).resolve()), config_sha256=digest(args.config),
            prompt_sha256=digest(prompt), prompt_patch_matches=patched,
            harness_sha256=digest("vagen/harness/failure_analysis.py"),
            seeds=seeds, max_turns=config["max_turns"], setting_hardware="1 x H100, TP=1",
            greedy=True, scorer="exact", versions=versions,
            slurm={k:os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "CUDA_VISIBLE_DEVICES")},
            oracle_definition="parseable previous prediction != current truth; perception-only errors do not trigger",
        )
        (out / "manifest.json").write_text(json.dumps(record, indent=2))
        print(json.dumps({"prepared": str(out), "model": args.model, "setting": args.setting, "episodes": len(seeds), "prompt_patch_matches": patched}))
    else:
        log=(out/'run.log').read_text(errors='replace')
        assert not re.search(r'lm_head\.weight\s*\|\s*MISSING',log), 'Invalid model load: output head was randomly initialized'
        rows = [json.loads(line) for line in (out/"validation/0.jsonl").read_text().splitlines() if line.strip()]
        events = [json.loads(p.read_text()) for p in (out/"episodes").glob("seed_*.json")]
        assert len(rows) == len(events) == len(seeds), (len(rows), len(events), len(seeds))
        assert sorted(int(r["env_seed"]) for r in rows) == sorted(seeds)
        assert sorted(r["seed"] for r in events) == sorted(seeds)
        by_seed = {r["seed"]: r for r in events}
        for row in rows:
            audit = by_seed[int(row["env_seed"])]
            assert "exception" not in audit, audit.get("exception")
            assert not any(e.get("env_error") for e in audit["events"])
            assert bool(row["traj_success"]) == audit["success"]
            assert audit["turns"] == sum(bool(e["executed"]) for e in audit["events"])
        result = {"completed_at":time.time(), "episodes":len(rows), "successes":sum(bool(r["traj_success"]) for r in rows), "retries":sum(e["retries"] for e in events), "log_integrity":"passed"}
        (out/"COMPLETE.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result))


if __name__ == "__main__":
    main()
