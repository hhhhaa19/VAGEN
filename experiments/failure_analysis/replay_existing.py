"""Recover structured trajectories from existing B/R transcripts on CPU."""
import argparse
import asyncio
import json
from pathlib import Path
import re
import yaml
from vagen.envs.sokoban.sokoban_env import Sokoban
from vagen.envs.sokoban.utils.utils import parse_response
from vagen.harness.failure_analysis import snapshot
from vagen.harness.verify.verify import section, relations, actions


def turn_groups(output):
    pieces = re.split(r"\nuser\n(.*?)\nassistant\n", output, flags=re.S)
    groups = []
    current = {"draft_text": pieces[0], "final_text": pieces[0], "note": None}
    for i in range(1, len(pieces), 2):
        message, response = pieces[i:i+2]
        if message.startswith("Your response above was not executed."):
            assert current["note"] is None, "Unexpected multiple retries in one turn"
            current.update(note=message, final_text=response)
        else:
            assert "observation" in message, message[:100]
            groups.append(current)
            current = {"draft_text":response, "final_text":response, "note":None}
    groups.append(current)
    return groups


def response(text):
    return dict(text=text, actions=actions(text), perception=section(text,"perception"), prediction=section(text,"prediction"),
                perception_parsed=relations(section(text,"perception")), prediction_parsed=relations(section(text,"prediction")))


async def main(args):
    cfg = yaml.safe_load(Path(args.config).read_text())["envs"][0]
    config = dict(cfg["config"])
    config.pop("state_reward", None)
    config["render_mode"] = "text"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    assert len(rows) == len({r["env_seed"] for r in rows})
    for row in rows:
        env = Sokoban(config)
        await env.reset(seed=int(row["env_seed"]))
        rec = dict(schema=1, source="existing_transcript_cpu_replay", setting=args.setting, seed=int(row["env_seed"]),
                   max_turns=cfg["max_turns"], max_actions_per_turn=env.config.max_actions_per_step,
                   initial=snapshot(env), events=[], retries=0, checked=None,
                   completion_tokens=None, prompt_tokens=None, retry_completion_tokens=None,
                   retry_prompt_tokens=None, discarded_draft_tokens=None)
        previous = None
        blocked = []
        groups = turn_groups(row["output"])
        done = False
        for k, group in enumerate(groups):
            assert not done
            before = snapshot(env)
            draft, final = response(group["draft_text"]), response(group["final_text"])
            _, _, done, info = await env.step(group["final_text"])
            after = snapshot(env)
            same = before["state"] == after["state"]
            event = dict(turn=k, before=before, after=after, previous_prediction=previous,
                         previous_prediction_parsed=relations(previous), draft=draft, final=final,
                         note=group["note"], checked=None, check_reason="archived_transcript",
                         executed=True, executed_actions=list(env.valid_actions),
                         previous_ineffective_actions=blocked,
                         draft_repeats_ineffective=bool(blocked and draft["actions"]==blocked),
                         repeats_ineffective=bool(blocked and final["actions"]==blocked),
                         same_image=same, format_correct=bool(info["format_correct"]),
                         terminated=bool(done), truncated=k+1==cfg["max_turns"] and not done,
                         success=bool(info["success"]), env_error=False)
            rec["events"].append(event)
            rec["retries"] += group["note"] is not None
            previous = final["prediction"]
            blocked = final["actions"] if same else []
        rec["success"] = bool(info["success"])
        rec["turns"] = len(rec["events"])
        rec["repeated_ineffective"] = sum(e["repeats_ineffective"] for e in rec["events"])
        rec["end_reason"] = "success" if rec["success"] else "turn_limit" if rec["turns"] == rec["max_turns"] else "unknown_archived_end"
        rec["replay_matches_log"] = rec["success"] == bool(row["traj_success"])
        assert rec["replay_matches_log"], rec["seed"]
        (out/f"seed_{rec['seed']}.json").write_text(json.dumps(rec))
        await env.close()
    print(json.dumps(dict(episodes=len(rows), successes=sum(bool(r["traj_success"]) for r in rows), replay_match=1.0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("input", "config", "out", "setting"):
        p.add_argument("--"+key, required=True)
    asyncio.run(main(p.parse_args()))
