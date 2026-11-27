"""CPU-only protocol checks before the formal job; no extra model sampling."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from vagen.harness.failure_analysis import (
    BaselineHarness, D1Harness, GenericHarness, RepeatHarness, OracleHarness,
    snapshot, describe,
)
from vagen.harness.verify.verify import VerifyHarness, GenericNoteHarness, NoRepeatHarness, actions, relations
from vagen.harness.concat import ConcatHarness
from vagen.rollout.client import Response, Usage
from vagen.rollout import run_episode
from vagen.envs._common.adapter import GymEnvAdapter
from vagen.envs._common.turn_limit import TurnLimit
from vagen.envs.sokoban.sokoban_env import Sokoban

P = "The box is above and left of the player, and the target is below and right of the player."
Q = "The box is below and right of the player, and the target is above and left of the player."


def answer(perception=P, prediction=P, act="Right"):
    return f"<perception>{perception}</perception><reasoning>Move.</reasoning><prediction>{prediction}</prediction><answer>{act}</answer>"


class Client:
    def __init__(self):
        self.calls = []
    def size(self, messages):
        return 1
    def reward_call(self, *args):
        pass
    async def create(self, messages, **kwargs):
        self.calls.append([(m["role"], m["content"]) for m in messages])
        i = len(self.calls)-1
        return Response(text=answer(perception=P if i % 2 == 0 else Q), conversation_id="x", token_ids=[1,2], call_id=i,
                        usage=Usage(prompt_tokens=100, completion_tokens=2, response_tokens=(i+1)*20))


class Tests(unittest.TestCase):
    def test_oracle_prediction_only_and_parser_gate(self):
        h = OracleHarness()
        truth = relations(P)
        checked, note, _ = h.decision(1, P, SimpleNamespace(text=answer(perception=Q)), truth, [])
        self.assertTrue(checked)
        self.assertIsNone(note, "Perception-only error must not trigger final O")
        self.assertIsNotNone(h.decision(1, Q, SimpleNamespace(text=answer()), truth, [])[1])
        self.assertFalse(h.decision(1, "O below S", SimpleNamespace(text=answer(perception=Q)), truth, [])[0])
        self.assertEqual(relations(describe(truth)), truth)

    def test_d1_incomplete_is_skipped(self):
        self.assertEqual(D1Harness().decision(1, "behind", SimpleNamespace(text=answer()), relations(P), [])[0:2], (False, None))

    def test_logged_protocol_matches_existing(self):
        async def once(cls):
            core = Sokoban(dict(render_mode="vision", strict_format=True, min_solution_steps=[1,5], map_partition="eval", map_partition_modulus=4, map_partition_eval_bucket=0))
            env = GymEnvAdapter(TurnLimit(core, 3), "Sokoban", {})
            client = Client()
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["FA_EPISODE_DIR"] = tmp
                result = await run_episode(env, cls(response_len=4000, floor=512), client, seed=12068, max_turns=3)
                files = list(Path(tmp).glob("seed_*.json"))
                record = json.loads(files[0].read_text()) if files else None
                return client.calls, result.turns, env.success, record
        for original, logged in [(ConcatHarness,BaselineHarness), (VerifyHarness,D1Harness), (GenericNoteHarness,GenericHarness), (NoRepeatHarness,RepeatHarness)]:
            a = asyncio.run(once(original))
            b = asyncio.run(once(logged))
            self.assertEqual(a[:3], b[:3], (original, logged))
            self.assertEqual(b[3]["turns"], b[1])
            self.assertEqual(b[3]["completion_tokens"], len(b[0])*2)
            self.assertEqual(b[3]["seed"], 12068)
            self.assertTrue(all("before" in e and "after" in e for e in b[3]["events"]))


if __name__ == "__main__":
    unittest.main()
