"""Offline check of the exact state scorer on real eval maps, all turns.

For each episode in a validation jsonl: replay the model's turns in a fresh env,
score <perception> against the state before the turn and <prediction> against the
state after it, next to reference descriptions (perfect, random, best constant,
"nothing changes").
"""
import asyncio, collections, itertools, json, random, re, sys
import yaml
from vagen.envs.sokoban.sokoban_env import Sokoban
from vagen.envs.sokoban.state_reward_spec import SPEC, exact_relations, relations
from vagen.envs._common.rewards.spatial import grouped_f1

W = SPEC.object_weights
V = ["above", "below", "same row"]; H = ["left", "right", "same column"]
VV = {"above": "above", "below": "below", "same": "same row"}
HH = {"left": "left", "right": "right", "same": "same column"}
TURN_SPLIT = re.compile(r"\nuser\n.*?\nassistant\n", re.S)

def sent(bv, bh, tv, th):
    return f"The box is {bv} and {bh} of the player, and the target is {tv} and {th} of the player"

def perfect(gold):
    return ", and ".join(f"the {g['object_id']} is {VV[g['vertical_relation']]} and "
                         f"{HH[g['horizontal_relation']]} of the player" for g in gold)

def score(text, gold):
    return grouped_f1(exact_relations(text), gold, W)

def tag(o, t):
    m = re.search(f"<{t}>(.*?)</{t}>", o, re.S)
    return m.group(1).strip() if m else ""

async def run(cfg_path, jsonl, out):
    cfg = yaml.safe_load(open(cfg_path))["envs"][0]
    c = dict(cfg["config"]); c.pop("state_reward", None); c["render_mode"] = "text"
    combos = [sent(*x) for x in itertools.product(V, H, V, H)]
    rng = random.Random(0)
    turns, eps = [], []
    for line in open(jsonl):
        d = json.loads(line)
        env = Sokoban(c); await env.reset(seed=d["env_seed"])
        segs = TURN_SPLIT.split(d["output"])
        for k, o in enumerate(segs):
            g0 = relations(env)
            _, _, done, info = await env.step(o)
            g1 = relations(env)
            perc, pred = tag(o, "perception"), tag(o, "prediction")
            turns.append(dict(
                seed=d["env_seed"], turn=k, perc=perc, pred=pred,
                effective=float(info["metrics"]["turn_metrics"]["action_is_effective"]),
                changed=float(perfect(g0) != perfect(g1)),
                m_perc=score(perc, g0), m_pred=score(pred, g1),
                perfect_perc=score(perfect(g0), g0),
                random_perc=score(sent(rng.choice(V), rng.choice(H), rng.choice(V), rng.choice(H)), g0),
                no_change_pred=score(perfect(g0), g1),
                copy_own_perc_pred=score(perc, g1),
                combo_perc=[score(t, g0) for t in combos],
                combo_pred=[score(t, g1) for t in combos]))
            if done:
                break
        eps.append(dict(seed=d["env_seed"], logged_success=d["traj_success"],
                        replay_success=float(bool(info.get("success"))), turns=k + 1))
        await env.close()
    n = len(turns); m = lambda k: sum(t[k] for t in turns) / n
    bp = max(range(len(combos)), key=lambda i: sum(t["combo_perc"][i] for t in turns))
    bq = max(range(len(combos)), key=lambda i: sum(t["combo_pred"][i] for t in turns))
    P = collections.Counter(t["perc"] for t in turns); Q = collections.Counter(t["pred"] for t in turns)
    res = dict(
        episodes=len(eps), turns=n,
        replay_matches_log=sum(e["logged_success"] == e["replay_success"] for e in eps) / len(eps),
        frac_turns_effective=m("effective"), frac_turns_relations_changed=m("changed"),
        perception=dict(model=m("m_perc"), random=m("random_perc"), perfect=m("perfect_perc"),
                        best_constant=sum(t["combo_perc"][bp] for t in turns) / n,
                        distinct_texts=len(P), top_text_share=P.most_common(1)[0][1] / n),
        prediction=dict(model=m("m_pred"), nothing_changes_true_state=m("no_change_pred"),
                        copy_own_perception=m("copy_own_perc_pred"),
                        best_constant=sum(t["combo_pred"][bq] for t in turns) / n,
                        distinct_texts=len(Q), top_text_share=Q.most_common(1)[0][1] / n),
        by_turn={k: dict(n=sum(1 for t in turns if t["turn"] == k),
                         perc=sum(t["m_perc"] for t in turns if t["turn"] == k) / max(1, sum(1 for t in turns if t["turn"] == k)),
                         pred=sum(t["m_pred"] for t in turns if t["turn"] == k) / max(1, sum(1 for t in turns if t["turn"] == k)))
                 for k in sorted({t["turn"] for t in turns})})
    print(json.dumps(res, indent=1))
    json.dump(dict(summary=res, turns=[{k: v for k, v in t.items() if not k.startswith("combo")} for t in turns]),
              open(out, "w"))

if __name__ == "__main__":
    asyncio.run(run(*sys.argv[1:4]))
