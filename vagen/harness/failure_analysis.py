"""Final evaluation harnesses with structured, seed-linked audit records.

B/G/R/D1 retain baseline-r's generation, parsing and retry semantics. O follows
final_eval_plan: compare only the prior parseable prediction with current truth.
Truth is recorded for every setting but enters a model message only for O.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from vagen.harness._common import assistant, obs_to_message, user
from vagen.harness.verify.verify import (
    VerifyHarness, D1_NOTE, G_NOTE, R_NOTE, relations, section, actions, same_image,
)
from vagen.envs.sokoban.state_reward_spec import relations as environment_relations


def sokoban_of(env):
    for _ in range(12):
        if env is None:
            break
        fields = vars(env)
        child = fields.get("env")
        if child is not None and "room_state" in vars(child):
            return env
        env = child if child is not None else fields.get("inner")
    raise RuntimeError("Cannot find Sokoban state: refusing an unauditable evaluation")


def snapshot(env):
    core = sokoban_of(env)
    return {
        "fixed": core.env.room_fixed.tolist(),
        "state": core.env.room_state.tolist(),
        "player": core.env.player_position.tolist(),
        "relations": {
            r["object_id"]: (r["vertical_relation"], r["horizontal_relation"])
            for r in environment_relations(core)
        },
    }


def describe(state):
    vertical = {"above": "above", "below": "below", "same": "in the same row"}
    horizontal = {"left": "left of", "right": "right of", "same": "in the same column as"}
    return ", and ".join(
        f"the {name} is {vertical[state[name][0]]} and {horizontal[state[name][1]]} the player"
        for name in ("box", "target")
    ) + "."


O_NOTE = (
    'Your response above was not executed. Last turn you predicted: "{prediction}". '
    'The actual state is: "{truth}". These do not match. Look at the image again, '
    'then give your full response again in the required format.'
)


def response_record(response):
    if response is None:
        return None
    return {
        "text": response.text,
        "actions": actions(response.text),
        "perception": section(response.text, "perception"),
        "prediction": section(response.text, "prediction"),
        "perception_parsed": relations(section(response.text, "perception")),
        "prediction_parsed": relations(section(response.text, "prediction")),
        "call_id": response.call_id,
        "stop_reason": response.stop_reason,
        "usage": {k: int(getattr(response.usage, k)) for k in
                  ("prompt_tokens", "completion_tokens", "response_tokens")},
    }


class LoggedHarness(VerifyHarness):
    setting = "B"

    def decision(self, turn, previous_prediction, draft, truth, blocked):
        if turn == 0:
            return False, None, "first_turn"
        expected = relations(previous_prediction)
        seen = relations(section(draft.text, "perception"))
        if self.setting == "B":
            return False, None, "baseline"
        if self.setting == "G":
            return True, G_NOTE, "generic"
        if self.setting == "R":
            if blocked and actions(draft.text) == blocked:
                return True, R_NOTE.format(actions=", ".join(blocked)), "repeat_ineffective"
            return bool(blocked), None, "not_repeated" if blocked else "no_ineffective_previous"
        if self.setting == "D1":
            if expected is None or seen is None:
                return False, None, "unparseable"
            return True, self.note(previous_prediction, section(draft.text, "perception")), "comparable"
        if self.setting == "O":
            if expected is None:
                return False, None, "unparseable_prediction"
            note = O_NOTE.format(prediction=previous_prediction, truth=describe(truth)) if expected != truth else None
            return True, note, "prediction_vs_truth"
        raise ValueError(self.setting)

    async def run_episode(self, client, env):
        record = {
            "schema": 1, "setting": self.setting, "seed": int(env.seed),
            "max_turns": env.max_turns, "started_at": time.time(),
            "events": [], "turns": 0, "checked": 0, "retries": 0,
            "completion_tokens": 0, "prompt_tokens": 0,
            "retry_completion_tokens": 0, "retry_prompt_tokens": 0,
            "discarded_draft_tokens": 0, "repeated_ineffective": 0,
        }
        try:
            await self._logged_run(client, env, record)
        except BaseException as exc:
            record["exception"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["finished_at"] = time.time()
            record["success"] = bool(getattr(env, "success", False))
            path = os.environ.get("FA_EPISODE_DIR")
            if not path:
                raise RuntimeError("FA_EPISODE_DIR must be set")
            destination = Path(path)
            destination.mkdir(parents=True, exist_ok=True)
            filename = destination / f"seed_{record['seed']}_{uuid.uuid4().hex}.json"
            temporary = filename.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, ensure_ascii=False))
            os.replace(temporary, filename)

    async def _logged_run(self, client, env, record):
        observation, _ = await env.reset()
        current = obs_to_message(observation)
        messages = [await env.system_prompt(), current]
        record["initial"] = snapshot(env)
        record["max_actions_per_turn"] = int(sokoban_of(env).config.max_actions_per_step)
        spent, previous_prediction, blocked = 0, None, []

        def charge(response, retry=False):
            record["completion_tokens"] += response.usage.completion_tokens
            record["prompt_tokens"] += response.usage.prompt_tokens
            if retry:
                record["retry_completion_tokens"] += response.usage.completion_tokens
                record["retry_prompt_tokens"] += response.usage.prompt_tokens

        while True:
            before = snapshot(env)
            draft, reason = await self._generate(client, messages, spent)
            if draft is None:
                record["end_reason"] = reason
                env.truncate(reason)
                return
            charge(draft)
            spent = draft.usage.response_tokens
            checked, note, check_reason = self.decision(
                record["turns"], previous_prediction, draft, before["relations"], blocked)
            event = {
                "turn": record["turns"], "before": before,
                "previous_prediction": previous_prediction,
                "previous_prediction_parsed": relations(previous_prediction),
                "draft": response_record(draft), "checked": checked,
                "check_reason": check_reason, "note": note,
                "previous_ineffective_actions": list(blocked),
                "draft_repeats_ineffective": bool(blocked and actions(draft.text) == blocked),
                "executed": False,
            }
            record["events"].append(event)
            record["checked"] += int(checked)
            final = draft
            if note is not None:
                record["retries"] += 1
                record["discarded_draft_tokens"] += draft.usage.completion_tokens
                messages.extend([assistant(draft.text), user(note)])
                final, reason = await self._generate(client, messages, spent)
                if final is None:
                    record["end_reason"] = reason
                    env.truncate(reason)
                    return
                charge(final, retry=True)
                spent = final.usage.response_tokens
            event["final"] = response_record(final)
            event["repeats_ineffective"] = bool(blocked and actions(final.text) == blocked)
            record["repeated_ineffective"] += int(event["repeats_ineffective"])
            record["turns"] += 1
            messages.append(assistant(final.text))
            previous_prediction = section(final.text, "prediction")
            observation, reward, terminated, truncated, info = await env.step(final)
            new_current = obs_to_message(observation)
            event.update({
                "executed": True, "after": snapshot(env),
                "executed_actions": list(sokoban_of(env).valid_actions),
                "same_image": same_image(current, new_current),
                "format_correct": bool(info.get("format_correct", False)),
                "terminated": bool(terminated), "truncated": bool(truncated),
                "success": bool(info.get("success", False)),
                "env_error": bool(info.get("env_error", False)),
            })
            blocked = actions(final.text) if event["same_image"] else []
            current = new_current
            if terminated or truncated:
                record["end_reason"] = "env_error" if event["env_error"] else "success" if event["success"] else "turn_limit" if truncated else "terminated"
                return
            messages.append(current)


class BaselineHarness(LoggedHarness):
    setting = "B"


class GenericHarness(LoggedHarness):
    setting = "G"


class RepeatHarness(LoggedHarness):
    setting = "R"


class D1Harness(LoggedHarness):
    setting = "D1"


class OracleHarness(LoggedHarness):
    setting = "O"
