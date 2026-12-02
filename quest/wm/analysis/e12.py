"""E1/E2 on training rollouts.

E1: how large is the world-model reward signal next to the outcome signal within a batch?
E2: within a batch, do episodes with more accurate perception succeed more often?

Perception/prediction accuracy is re-scored with the exact parser on a replay of each
episode, so judge-trained and exact-trained runs are measured the same way.
"""
import asyncio, json, math, re, statistics as st, sys
import yaml
from vagen.envs.sokoban.sokoban_env import Sokoban
from vagen.envs.sokoban.state_reward_spec import SPEC, exact_relations, relations
from vagen.envs._common.rewards.spatial import grouped_f1

W = SPEC.object_weights
TURN_SPLIT = re.compile(r"\nuser\n.*?\nassistant\n", re.S)

def tag(o, t):
    m = re.search(f"<{t}>(.*?)</{t}>", o, re.S)
    return m.group(1).strip() if m else ""

def corr(x, y):
    if len(x) < 3 or st.pstdev(x) == 0 or st.pstdev(y) == 0: return float("nan")
    mx, my = st.fmean(x), st.fmean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (len(x) * st.pstdev(x) * st.pstdev(y))

async def episode(c, d):
    env = Sokoban(c); await env.reset(seed=d["env_seed"])
    perc, pred, info = [], [], {}
    for o in TURN_SPLIT.split(d["output"]):
        g0 = relations(env)
        _, _, done, info = await env.step(o)
        g1 = relations(env)
        perc.append(grouped_f1(exact_relations(tag(o, "perception")), g0, W))
        pred.append(grouped_f1(exact_relations(tag(o, "prediction")), g1, W))
        if done: break
    await env.close()
    return dict(perc=st.fmean(perc), perc0=perc[0], pred=st.fmean(pred),
                ok=float(bool(info.get("success"))) == d["traj_success"])

async def main(cfg_path, run_dir, out, steps):
    cfg = yaml.safe_load(open(cfg_path))["envs"][0]
    c = dict(cfg["config"]); c.pop("state_reward", None); c["render_mode"] = "text"
    rows = []
    for s in steps:
        L = [json.loads(l) for l in open(f"{run_dir}/rollout_data/{s}.jsonl")]
        E = [await episode(c, d) for d in L]
        succ = [d["traj_success"] for d in L]
        aux = [d["state_estimation_reward"] + d["transition_prediction_reward"] for d in L]
        outc = [d["score"] - a for d, a in zip(L, aux)]
        perc = [e["perc"] for e in E]; perc0 = [e["perc0"] for e in E]; pred = [e["pred"] for e in E]
        win = [p for p, y in zip(perc0, succ) if y == 1]; lose = [p for p, y in zip(perc0, succ) if y == 0]
        r = dict(step=s, n=len(L), replay_ok=st.fmean(e["ok"] for e in E), success=st.fmean(succ),
                 std_outcome=st.pstdev(outc), std_aux=st.pstdev(aux), mean_aux=st.fmean(aux),
                 aux_share_of_var=st.pvariance(aux) / (st.pvariance(aux) + st.pvariance(outc)),
                 perc=st.fmean(perc), pred=st.fmean(pred),
                 corr_aux_success=corr(aux, succ), corr_perc0_success=corr(perc0, succ),
                 corr_perc_success=corr(perc, succ),
                 perc0_win=st.fmean(win) if win else float("nan"),
                 perc0_lose=st.fmean(lose) if lose else float("nan"))
        rows.append(r)
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)
    json.dump(rows, open(out, "w"), indent=1)

if __name__ == "__main__":
    a = sys.argv
    asyncio.run(main(a[1], a[2], a[3], [int(x) for x in a[4].split(",")]))
