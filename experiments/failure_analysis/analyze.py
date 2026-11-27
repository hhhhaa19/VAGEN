"""Deterministic single-box Sokoban analysis; standard library only.

Rules fixed before inspecting final test outcomes. Exhaustive finite-state search
distinguishes solved, unreachable and reachable; there is no depth cutoff.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
from collections import Counter, defaultdict, deque
import csv
from functools import lru_cache
import json
from pathlib import Path
import re


def load_exact_parser():
    """Load only the inspected closed-vocabulary parser, without the GPU stack."""
    path=Path(__file__).resolve().parents[2]/'vagen/envs/sokoban/state_reward_spec.py'
    names={'_VERTICAL_PHRASES','_HORIZONTAL_PHRASES','_OBJECT_CLAUSE','_one_relation','exact_relations'}
    nodes=[]
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets):
            nodes.append(node)
    namespace={'re':re}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['exact_relations']


EXACT_PARSE=load_exact_parser()


def spatial_f1(text,truth):
    """Repository grouped F1 specialized to exactly one box and one target.

    With one gold item per type, optimal bipartite matching is the maximum
    similarity over predicted items; duplicates remain in the precision denominator.
    """
    parsed=EXACT_PARSE(text or '')
    total=0.0
    for name in ('box','target'):
        items=[p for p in parsed if p['object_id']==name]
        scores=[sum(p[k] is not None and p[k]==truth[name][i] for i,k in enumerate(('vertical_relation','horizontal_relation')))/2 for p in items]
        total+=0.5*2*max(scores,default=0)/(len(items)+1)
    return total

MOVES = {"up":(-1,0), "down":(1,0), "left":(0,-1), "right":(0,1)}


class Board:
    def __init__(self, fixed):
        self.fixed = tuple(tuple(row) for row in fixed)
        self.floor = {(r,c) for r,row in enumerate(fixed) for c,v in enumerate(row) if v != 0}
        goals = [(r,c) for r,row in enumerate(fixed) for c,v in enumerate(row) if v == 2]
        assert len(goals) == 1, "Only single-box environments are supported"
        self.goal = goals[0]
        reverse = defaultdict(list)
        for player in self.floor:
            for box in self.floor - {player}:
                state = (player,box)
                for action in MOVES:
                    dest = self.move(state,action)
                    if dest != state:
                        reverse[dest].append(state)
        queue = deque((p,self.goal) for p in self.floor - {self.goal})
        self.distances = {s:0 for s in queue}
        while queue:
            state = queue.popleft()
            for before in reverse[state]:
                if before not in self.distances:
                    self.distances[before] = self.distances[state]+1
                    queue.append(before)

    def move(self,state,action):
        player,box = state
        dr,dc = MOVES[action.lower()]
        next_player = (player[0]+dr,player[1]+dc)
        if next_player not in self.floor:
            return state
        if next_player == box:
            next_box = (box[0]+dr,box[1]+dc)
            if next_box not in self.floor:
                return state
            return next_player,next_box
        return next_player,box

    def state(self,grid):
        player = [(r,c) for r,row in enumerate(grid) for c,v in enumerate(row) if v == 5]
        box = [(r,c) for r,row in enumerate(grid) for c,v in enumerate(row) if v in (3,4)]
        assert len(player) == len(box) == 1
        return player[0],box[0]

    def render_grid(self,state):
        player,box = state
        grid = [list(row) for row in self.fixed]
        grid[box[0]][box[1]] = 3 if box == self.goal else 4
        grid[player[0]][player[1]] = 5
        return grid

    def distance(self,state):
        return self.distances.get(state)

    def play(self,state,actions):
        for action in actions:
            if state[1] == self.goal:
                break
            if action.lower() not in MOVES:
                break
            state = self.move(state,action)
        return state


@lru_cache(maxsize=1024)
def board_for(fixed):
    return Board(fixed)


def relation_status(parsed,truth):
    if parsed is None:
        return "unparseable"
    norm = lambda x:{k:tuple(v) for k,v in x.items()}
    return "correct" if norm(parsed) == norm(truth) else "wrong"


def improvement(before,after):
    if before is None:
        return "better" if after is not None else "same"
    if after is None:
        return "worse"
    return "better" if after < before else "worse" if after > before else "same"


def analyze_episode(rec):
    assert "exception" not in rec, rec.get("exception")
    board = board_for(tuple(tuple(row) for row in rec["initial"]["fixed"]))
    state = board.state(rec["initial"]["state"])
    initial_distance = board.distance(state)
    assert initial_distance is not None and initial_distance > 0
    d0 = initial_distance
    action_rows,turn_rows = [],[]
    flags = Counter()
    first_bad_turn = None
    recoverable = False
    for event in rec["events"]:
        if not event["executed"]:
            continue
        k = event["turn"]
        assert not event.get("env_error")
        assert board.render_grid(state) == event["before"]["state"], (rec["seed"],k,"before")
        start = state
        actions = event["executed_actions"]
        future_budget = (rec["max_turns"]-k-1)*rec["max_actions_per_turn"]
        bad_turn = False
        if not actions:
            flags["NO_ACTION"] += 1
        if event["repeats_ineffective"]:
            flags["REPEAT"] += 1
        for i,action in enumerate(actions):
            before_distance = board.distance(state)
            next_state = board.move(state,action)
            after_distance = board.distance(next_state)
            row = dict(setting=rec["setting"],seed=rec["seed"],turn=k,action_idx=i,action=action,
                       blocked=next_state==state,pushed_box=next_state[1]!=state[1],
                       d_before=before_distance,d_after=after_distance,solvable_after=after_distance is not None,
                       actions_left=future_budget+len(actions)-i-1,
                       regress=before_distance is not None and after_distance is not None and after_distance>before_distance,
                       deadlock=after_distance is None)
            row["out_of_budget"] = after_distance is not None and after_distance>row["actions_left"]
            for field,event_name in [("blocked","BLOCKED"),("regress","REGRESS"),("deadlock","DEADLOCK"),("out_of_budget","OUT_OF_BUDGET")]:
                if row[field]:
                    flags[event_name] += 1
            bad_turn |= row["blocked"] or row["regress"] or row["deadlock"]
            action_rows.append(row)
            state = next_state
        assert board.render_grid(state) == event["after"]["state"], (rec["seed"],k,"after")
        assert (state[1] == board.goal) == event["success"]
        d_before,d_after = board.distance(start),board.distance(state)
        if first_bad_turn is None and bad_turn:
            first_bad_turn = k
            # Corrections occur at the next generation boundary, after ALL actions
            # in this turn. Require that the logged episode reached that boundary.
            recoverable = (k+1 < rec["turns"] and d_after is not None and d_after>0 and d_after<=future_budget)
        perception = relation_status(event["draft"]["perception_parsed"],event["before"]["relations"])
        final_perception = relation_status(event["final"]["perception_parsed"],event["before"]["relations"])
        prediction = relation_status(event["previous_prediction_parsed"],event["before"]["relations"]) if k else "first_turn"
        final_prediction = relation_status(event["final"]["prediction_parsed"],event["after"]["relations"])
        draft_state = board.play(start,event["draft"]["actions"])
        draft_distance = board.distance(draft_state)
        note = event["note"] is not None
        previous_events=[e for e in rec['events'] if e['executed'] and e['turn']<k]
        row = dict(setting=rec["setting"],seed=rec["seed"],turn=k,initial_distance=d0,format_ok=event["format_correct"],n_actions=len(actions),
                   d_before=d_before,d_after=d_after,action_quality=improvement(d_before,d_after),
                   draft_perception=perception,final_perception=final_perception,previous_prediction=prediction,
                   perception_f1=spatial_f1(event['final']['perception'],event['before']['relations']),
                   prediction_f1=spatial_f1(event['final']['prediction'],event['after']['relations']),
                   final_prediction=final_prediction,
                   opportunity=k>0,comparable=k>0 and perception!="unparseable" and prediction!="unparseable",
                   checked=event["checked"],note_inserted=note,
                   action_changed=note and event["draft"]["actions"]!=event["final"]["actions"],
                   draft_distance=draft_distance,revision_quality=improvement(draft_distance,d_after) if note else "not_revised",
                   repeats_ineffective=event["repeats_ineffective"],success=rec["success"],
                   draft_actions=event["draft"]["actions"],final_actions=event["final"]["actions"],
                   note_text=event["note"],
                   draft_text=event['draft']['text'],final_text=event['final']['text'],
                   perception_parsed=event['final']['perception_parsed'],prediction_parsed=event['final']['prediction_parsed'],
                   true_relations=event['before']['relations'],
                   turn_effective=start[0]!=state[0],same_image=event['same_image'],
                   same_answer_as_prev=event['final']['actions']==previous_events[-1]['final']['actions'] if previous_events else None,
                   remaining_action_budget=future_budget)
        row["detection"] = (
            "TP" if note and prediction=="wrong" else "FP" if note else "FN" if prediction=="wrong" else "TN"
        ) if row["comparable"] else "not_comparable"
        turn_rows.append(row)
    assert (state[1]==board.goal) == rec["success"], (rec["seed"],"outcome")
    end_distance = board.distance(state)
    if rec["success"]:
        classification = "SUCCESS"
    elif not action_rows:
        classification = "NO_ACTION"
    elif flags["DEADLOCK"]:
        classification = "DEADLOCK"
    elif flags["REPEAT"]:
        classification = "LOOP"
    elif end_distance is None:
        classification = "UNDETERMINED"
    elif end_distance >= d0:
        classification = "DRIFT"
    else:
        classification = "SLOW"
    first_bad=next((t for t in turn_rows if t['turn']==first_bad_turn),None)
    summary = dict(setting=rec['setting'],seed=rec["seed"],success=rec["success"],failure_type=classification,
                   initial_distance=d0,final_distance=end_distance,turns=rec["turns"],actions=len(action_rows),
                   first_bad_turn=first_bad_turn,recoverable_at_next_feedback=bool(not rec["success"] and recoverable),
                   first_bad_perception=first_bad['final_perception'] if first_bad else None,
                   remaining_action_budget=(rec['max_turns']-rec['turns'])*rec['max_actions_per_turn'],
                   end_reason=rec.get("end_reason"),events=dict(flags),
                   completion_tokens=rec.get("completion_tokens"),prompt_tokens=rec.get("prompt_tokens"),
                   retry_completion_tokens=rec.get("retry_completion_tokens"),retry_prompt_tokens=rec.get("retry_prompt_tokens"),
                   discarded_draft_tokens=rec.get("discarded_draft_tokens"),retries=rec["retries"])
    return summary,turn_rows,action_rows


def csv_write(path,rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)


def analyze_run(run,out):
    records = [json.loads(p.read_text()) for p in sorted((run/"episodes").glob("seed_*.json"))]
    assert records, run
    assert len(records)==len({r["seed"] for r in records}), "Duplicate episodes: select one complete attempt"
    eps,turns,atomic=[],[],[]
    for rec in records:
        ep,ts,aa=analyze_episode(rec)
        eps.append(ep); turns.extend(ts); atomic.extend(aa)
    errors=[]
    comparable=[t for t in turns if t["comparable"]]
    noted=[t for t in turns if t["note_inserted"]]
    changed=[t for t in noted if t["action_changed"]]
    improved=[t for t in changed if t["revision_quality"]=="better"]
    failures=[e for e in eps if not e["success"]]
    detection=Counter(t["detection"] for t in comparable)
    total=lambda k:sum(e[k] for e in eps) if all(e[k] is not None for e in eps) else None
    summary=dict(
        episodes=len(eps),successes=sum(e["success"] for e in eps),success_rate=sum(e["success"] for e in eps)/len(eps),
        replay_matches= len(eps),failure_types=dict(Counter(e["failure_type"] for e in eps)),
        event_episodes={k:sum(e["events"].get(k,0)>0 for e in eps) for k in ("BLOCKED","REGRESS","DEADLOCK","REPEAT","NO_ACTION","OUT_OF_BUDGET")},
        recoverable_failures=sum(e["recoverable_at_next_feedback"] for e in failures),failure_count=len(failures),
        by_difficulty={str(d):dict(episodes=sum(e["initial_distance"]==d for e in eps),failures=sum(e["initial_distance"]==d and not e["success"] for e in eps)) for d in sorted({e["initial_distance"] for e in eps})},
        perception_vs_action={p:dict(Counter(t["action_quality"] for t in turns if t["final_perception"]==p)) for p in ("correct","wrong","unparseable")},
        perception_status=dict(Counter(t["final_perception"] for t in turns)),
        prediction_status=dict(Counter(t["final_prediction"] for t in turns)),
        perception_f1=sum(t['perception_f1'] for t in turns)/len(turns) if turns else None,
        prediction_f1=sum(t['prediction_f1'] for t in turns)/len(turns) if turns else None,
        actions_per_turn=dict(Counter(str(t["n_actions"]) for t in turns)),
        funnel=dict(opportunities=sum(t["opportunity"] for t in turns),comparable=len(comparable),
                    checked=sum(t["checked"] is True for t in turns) if all(t["checked"] is not None for t in turns) else None,notes=len(noted),changed_actions=len(changed),
                    improved_actions=len(improved),improved_then_success=sum(t["success"] for t in improved)),
        revision_quality=dict(Counter(t["revision_quality"] for t in noted)),
        detection_on_comparable=dict(detection) if records[0]["setting"]=="D1" else None,
        precision=detection["TP"]/(detection["TP"]+detection["FP"]) if records[0]["setting"]=="D1" and detection["TP"]+detection["FP"] else None,
        recall_on_comparable=detection["TP"]/(detection["TP"]+detection["FN"]) if records[0]["setting"]=="D1" and detection["TP"]+detection["FN"] else None,
        tokens={k:total(k) for k in ("completion_tokens","prompt_tokens","retry_completion_tokens","retry_prompt_tokens","discarded_draft_tokens")},
        rule_version="2026-11-27-v1",analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source=str(run),setting=records[0]["setting"],
        caveats=["Detection precision/recall applies to D1 comparable turns only; report parser coverage separately.",
                 "Recoverability is measured after all actions in the first bad turn, requires an observed next turn and enough action budget; not an intervention upper bound.",
                 "Perception/action association is descriptive, not causal; unparseable is separate from wrong.",
                 "Retry tokens count additional model calls; paired total-cost differences are reported separately."])
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    (out/"episodes.json").write_text(json.dumps(eps,indent=2))
    csv_write(out/"episodes.csv",eps); csv_write(out/"turns.csv",turns); csv_write(out/"actions.csv",atomic)
    print(json.dumps({k:summary[k] for k in ("source","episodes","successes","failure_types","funnel")}))
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    analyze_run(args.run,args.out)
