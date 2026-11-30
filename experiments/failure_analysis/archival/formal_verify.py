"""Self-verification: check the last prediction against the new perception.

D1 (``VerifyHarness``). Each turn is generated exactly as in ``ConcatHarness``. If the
agent's ``<perception>`` this turn contradicts its ``<prediction>`` from the previous turn,
that response is not executed: it stays in the conversation, a user message stating both
descriptions follows, and the turn is generated once more. Only the second response
reaches the environment. When the two agree, or either cannot be parsed, the turn is
exactly what concat would have produced.

G (``GenericNoteHarness``). The same retry on every turn after the first, with a note that
names neither description. It controls for the second attempt and the extra text.

R (``NoRepeatHarness``). The same retry when the agent repeats exactly the actions that
just left the image unchanged, with a note stating that rule. It controls for a trivial
loop fix.

O (``OracleHarness``). D1 with the true state in place of the agent's perception: the
retry follows when the last prediction (if it parses) disagrees with the environment's
real layout, and the note states that layout in D1's format. An unparseable prediction is
not checked, as in D1. It is the upper bound on prediction-error feedback (analysis only).
Every turn it also counts misperceptions and wrong predictions against the truth, and what
D1 would have done (false alarms, misses).

O-full (``OracleFullHarness``). The broader oracle: it also retries when only the
perception is wrong, and its note gives a verdict on each. Optional.

B (``BaselineHarness``). Never retries, so it is exactly concat; it only adds the log.

All share one loop and keep one conversation per episode, so rows and metrics are
assembled as for concat. Select one with an import path, e.g.
``trainer.harness=vagen.harness.verify:VerifyHarness``. When ``$VERIFY_LOG`` is set, one
JSON line per episode is appended: the seed, success, model calls and generated tokens,
the setting's counts, and ``turn_log`` with one record per turn (the prediction checked,
the perception, whether the turn was checked and retried, the actions before and after the
retry, and whether the executed actions left the frame unchanged). Logging never changes
what is executed.
"""

from __future__ import annotations

import json
import os
import re

from vagen.envs.sokoban.state_reward_spec import exact_relations
from vagen.envs.sokoban.state_reward_spec import relations as true_relations
from vagen.envs.sokoban.utils.utils import parse_response
from vagen.harness._common import assistant, obs_to_message, user
from vagen.harness.concat import ConcatHarness

D1_NOTE = (
    "Your response above was not executed. Last turn you predicted: \"{prediction}\". "
    "Now you perceive: \"{perception}\". These do not match. Look at the image again, "
    "then give your full response again in the required format."
)
G_NOTE = (
    "Your response above was not executed. Check your previous judgment against the "
    "current image, then give your full response again in the required format."
)
R_NOTE = (
    "Your response above was not executed. Last turn your action(s) \"{actions}\" did not "
    "change the image. Do not repeat an action that had no effect. Choose a different "
    "action, then give your full response again in the required format."
)
O_NOTE = (
    "Your response above was not executed. Last turn you predicted: \"{prediction}\". "
    "The actual state is: \"{truth}\". These do not match. Look at the image again, "
    "then give your full response again in the required format."
)
O_FULL_NOTE = (
    "Your response above was not executed. {findings} The true state now is: \"{truth}\". "
    "Look at the image again, then give your full response again in the required format."
)


def section(text: str | None, name: str) -> str | None:
    match = re.search(rf"<{name}>(.*?)</{name}>", text or "", re.S)
    return match.group(1).strip() if match else None


def relations(text: str | None) -> dict | None:
    """Box and target relations to the player, or None unless both are fully stated."""
    if text is None:
        return None
    found = {}
    for item in exact_relations(text):
        pair = (item["vertical_relation"], item["horizontal_relation"])
        if None in pair or item["object_id"] in found:
            return None
        found[item["object_id"]] = pair
    return found if set(found) == {"box", "target"} else None


def actions(text: str | None) -> list[str]:
    """The actions the environment would execute, or [] when the format is wrong."""
    parsed = parse_response(text or "", prompt_format="wm")
    return list(parsed["actions"]) if parsed.get("format_correct") else []


def same_image(before, after) -> bool | None:
    """Whether two observation messages show identical frames, or None without images."""
    first = list((before or {}).get("images") or [])
    second = list((after or {}).get("images") or [])
    if not first or len(first) != len(second):
        return None
    return all(
        a.size == b.size and a.mode == b.mode and a.tobytes() == b.tobytes()
        for a, b in zip(first, second)
    )


class VerifyHarness(ConcatHarness):
    """D1: retry a turn whose perception contradicts the previous prediction.

    Subclasses change only ``decide`` (when to retry and what to say) and ``init_stats``.
    """

    setting = "D1"

    # ---------------------------------------------------------------- the decision
    def note(self, prediction: str | None, perception: str | None) -> str | None:
        """The message to send before a retry, or None to execute the response as is."""
        expected, seen = relations(prediction), relations(perception)
        if expected is None or seen is None:
            return None
        if expected == seen:
            return None
        return D1_NOTE.format(prediction=prediction, perception=perception)

    def decide(self, env, prediction, perception, text, blocked, stats) -> str | None:
        """Called on every turn after the first, before the response is executed."""
        if relations(prediction) and relations(perception):
            stats["checked"] += 1
        return self.note(prediction, perception)

    def init_stats(self, stats) -> None:
        pass

    # ---------------------------------------------------------------- the loop
    async def _generate(self, client, messages, spent):
        pending = 0 if not spent else client.size([messages[-1]])
        limit = self.generation_limit(self.response_len, self.floor, spent, pending)
        if limit == 0:
            return None, "no_room"
        response = await client.create(messages, **self.sampling(limit))
        if self.empty(response):
            return None, "empty_generation"
        # Logging only: every model call this episode, retries included.
        self._calls = getattr(self, "_calls", 0) + 1
        usage = getattr(response, "usage", None)
        self._gen_tokens = getattr(self, "_gen_tokens", 0) + int(
            getattr(usage, "completion_tokens", 0) or 0
        )
        return response, None

    async def run_episode(self, client, env) -> None:
        # ``seed`` is the runner's ScoringSeam attribute; it pairs episodes across settings.
        stats = {"setting": self.setting, "seed": getattr(env, "seed", None),
                 "turns": 0, "checked": 0, "retries": 0}
        self._calls, self._gen_tokens = 0, 0
        try:
            await self._run(client, env, stats)
        finally:
            success = getattr(env, "success", None)
            stats["success"] = None if success is None else bool(success)
            stats["calls"], stats["gen_tokens"] = self._calls, self._gen_tokens
            path = os.environ.get("VERIFY_LOG")
            if path:
                with open(path, "a") as f:
                    f.write(json.dumps(stats) + "\n")

    async def _run(self, client, env, stats) -> None:
        # no_effect / repeats / unchecked / turn_log are logging only: a turn whose executed
        # actions left the frame unchanged, a turn that executes exactly those actions
        # again (the proposal's "repeated blocked action"), and a turn without frames.
        stats.update({"no_effect": 0, "repeats": 0, "unchecked": 0, "turn_log": []})
        self.init_stats(stats)
        observation, _info = await env.reset()
        current = obs_to_message(observation)
        messages = [await env.system_prompt(), current]
        spent = 0
        previous_prediction = None
        blocked: list[str] = []  # last turn's actions, if they left the frame unchanged

        while True:
            response, reason = await self._generate(client, messages, spent)
            if response is None:
                env.truncate(reason)
                return
            spent = response.usage.response_tokens
            record = {"turn": stats["turns"] + 1,
                      "prediction": previous_prediction if stats["turns"] > 0 else None,
                      "perception": section(response.text, "perception"),
                      "checked": False, "retried": False,
                      "actions_first": actions(response.text)}
            stats["turn_log"].append(record)

            if stats["turns"] > 0:
                checked_before = stats["checked"]
                note = self.decide(env, previous_prediction, record["perception"],
                                   response.text, blocked, stats)
                record["checked"] = stats["checked"] > checked_before
                if note is not None:
                    stats["retries"] += 1
                    record["retried"] = True
                    messages.append(assistant(response.text))
                    messages.append(user(note))
                    response, reason = await self._generate(client, messages, spent)
                    if response is None:
                        env.truncate(reason)
                        return
                    spent = response.usage.response_tokens
                    record["perception_after_retry"] = section(response.text, "perception")

            stats["turns"] += 1
            messages.append(assistant(response.text))
            previous_prediction = section(response.text, "prediction")
            executed = actions(response.text)
            record["actions_executed"] = executed
            record["repeat"] = bool(blocked) and executed == blocked
            stats["repeats"] += record["repeat"]
            observation, _reward, terminated, truncated, _info = await env.step(response)
            if terminated or truncated:
                return
            previous, current = current, obs_to_message(observation)
            unchanged = same_image(previous, current)
            if unchanged is None:
                stats["unchecked"] += 1
            record["no_effect"] = None if unchanged is None else bool(unchanged and executed)
            blocked = executed if (unchanged and executed) else []
            stats["no_effect"] += bool(blocked)
            messages.append(current)


class BaselineHarness(VerifyHarness):
    """B: never retries, so every turn is exactly what concat produces; adds only the log."""

    setting = "B"

    def decide(self, env, prediction, perception, text, blocked, stats):
        return None


class GenericNoteHarness(VerifyHarness):
    """G: retry every turn after the first with a note that carries no state."""

    setting = "G"

    def note(self, prediction, perception):
        return G_NOTE


class NoRepeatHarness(VerifyHarness):
    """R: retry a turn that repeats exactly the actions which just left the image unchanged.

    It controls for a trivial loop fix. "No effect" is judged only from the two frames the
    agent saw, never from the true state. The retry and its single re-generation work as
    in D1, so B, G, R and D1 differ only in when a note is sent and what it says.
    """

    setting = "R"

    def decide(self, env, prediction, perception, text, blocked, stats):
        if not blocked:
            return None
        stats["checked"] += 1
        if actions(text) != blocked:
            return None
        return R_NOTE.format(actions=", ".join(blocked))


_VERTICAL_TEXT = {"above": "above", "below": "below", "same": "in the same row"}
_HORIZONTAL_TEXT = {"left": "left of", "right": "right of", "same": "in the same column as"}


def describe(state: dict) -> str:
    """A relation dict as a sentence in the environment's own vocabulary."""
    parts = []
    for name in ("box", "target"):
        vertical, horizontal = state[name]
        parts.append(f"the {name} is {_VERTICAL_TEXT[vertical]} and "
                     f"{_HORIZONTAL_TEXT[horizontal]} the player")
    sentence = ", and ".join(parts) + "."
    return sentence[0].upper() + sentence[1:]


def sokoban_of(env, depth: int = 8):
    """The Sokoban env under the harness's wrappers (seam, adapter, state reward), or None."""
    for _ in range(depth):
        if env is None:
            return None
        if hasattr(getattr(env, "env", None), "room_state"):
            return env
        env = getattr(env, "env", None) or getattr(env, "inner", None)
    return None


def true_state(env) -> dict | None:
    """The real box and target relations, or None unless exactly one of each exists."""
    sokoban = sokoban_of(env)
    if sokoban is None:
        return None
    found = {}
    for item in true_relations(sokoban):
        if item["object_id"] in found:
            return None
        found[item["object_id"]] = (item["vertical_relation"], item["horizontal_relation"])
    return found if set(found) == {"box", "target"} else None


_ORACLE_COUNTS = ("prediction_wrong", "perception_wrong", "both_wrong", "no_truth",
                  "d1_comparable", "d1_fires", "d1_false_alarm", "d1_missed")


class OracleHarness(VerifyHarness):
    """O: D1 with the true state in place of the perception (the plan's definition)."""

    setting = "O"

    def init_stats(self, stats) -> None:
        for key in _ORACLE_COUNTS:
            stats[key] = 0

    def count(self, truth, expected, seen, stats):
        """Count this turn's errors against the truth; (prediction_wrong, perception_wrong)."""
        prediction_wrong = expected is not None and expected != truth
        perception_wrong = seen is not None and seen != truth
        stats["prediction_wrong"] += prediction_wrong
        stats["perception_wrong"] += perception_wrong
        stats["both_wrong"] += prediction_wrong and perception_wrong
        if expected is not None and seen is not None:
            # What D1 would have done on this turn, judged by the truth.
            stats["d1_comparable"] += 1
            d1_fires = expected != seen
            stats["d1_fires"] += d1_fires
            stats["d1_false_alarm"] += d1_fires and not prediction_wrong
            stats["d1_missed"] += prediction_wrong and not d1_fires
        return prediction_wrong, perception_wrong

    def decide(self, env, prediction, perception, text, blocked, stats):
        truth = true_state(env)
        if truth is None:
            stats["no_truth"] += 1
            return None
        expected, seen = relations(prediction), relations(perception)
        prediction_wrong, _ = self.count(truth, expected, seen, stats)
        if expected is None:
            return None  # an unparseable prediction is not checked, as in D1
        stats["checked"] += 1
        if not prediction_wrong:
            return None
        return O_NOTE.format(prediction=prediction, truth=describe(truth))


class OracleFullHarness(OracleHarness):
    """O-full: also retries on a wrong perception; the note gives a verdict on each."""

    setting = "O-full"

    def decide(self, env, prediction, perception, text, blocked, stats):
        truth = true_state(env)
        if truth is None:
            stats["no_truth"] += 1
            return None
        expected, seen = relations(prediction), relations(perception)
        if expected is None and seen is None:
            return None
        stats["checked"] += 1
        prediction_wrong, perception_wrong = self.count(truth, expected, seen, stats)
        if not (prediction_wrong or perception_wrong):
            return None
        findings = []
        if expected is not None:
            verdict = "This was wrong." if prediction_wrong else "This was correct."
            findings.append(f"Last turn you predicted: \"{prediction}\". {verdict}")
        if seen is not None:
            verdict = "This is wrong." if perception_wrong else "This is correct."
            findings.append(f"Now you perceive: \"{perception}\". {verdict}")
        return O_FULL_NOTE.format(findings=" ".join(findings), truth=describe(truth))
