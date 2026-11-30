"""Audit Kinter's full validation log against our independent B evaluation.

Consumes downloaded original files and a CPU-only Quest replay. No model calls.
"""
from pathlib import Path
from collections import Counter
import csv, hashlib, html, importlib.util, json, re, statistics, zipfile

BASE=Path(__import__('os').environ['VAGEN_FA_RAW_ROOT'])
AUDIT=BASE/'work/wandb_audit/qx6hyfqc'
SOURCE=AUDIT/'shared_eval_step100'
REPLAY=AUDIT/'full_replay'
CURRENT=BASE/'work/quest/final_runs/newprompt/B/attempt_4084889'
OUT=BASE/'outputs/wandb_reconciliation_full'
OUT.mkdir(exist_ok=True)

def read_jsonl(path):
    rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    assert len(rows)==256 and len({r['env_seed'] for r in rows})==256
    return {int(r['env_seed']):r for r in rows}

def split_turns(text):
    return re.split(r'\nuser\n.*?\nassistant\n',text,flags=re.S)

def dump(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2))

old=read_jsonl(SOURCE/'validation_100.jsonl')
new=read_jsonl(CURRENT/'validation/0.jsonl')
assert old.keys()==new.keys()
assert all(old[s]['input']==new[s]['input'] for s in old)
assert {r['step'] for r in old.values()}=={100}
original_floor=json.loads((SOURCE/'np_floor_100.json').read_text())
old_floor=json.loads((REPLAY/'historical_rescored.json').read_text())
new_floor=json.loads((REPLAY/'independent_rescored.json').read_text())

def numeric_equal(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(numeric_equal(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(numeric_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):return abs(a-b)<1e-12
    return a==b

assert numeric_equal(original_floor,old_floor), 'Historical rescore differs from supplied result'
assert old_floor['summary']['replay_matches_log']==new_floor['summary']['replay_matches_log']==1
new_reference=json.loads((BASE/'outputs/final_analysis/newprompt/B/summary.json').read_text())
assert abs(new_floor['summary']['perception']['model']-new_reference['perception_f1'])<1e-12
assert abs(new_floor['summary']['prediction']['model']-new_reference['prediction_f1'])<1e-12
assert hashlib.sha256((SOURCE/'wm_floor.py').read_bytes()).digest()==hashlib.sha256((BASE/'work/quest/wm_floor.py').read_bytes()).digest()

w=next(x for x in json.loads((AUDIT/'validation_metrics.json').read_text()) if x['step']==100)
wandb_fields=['traj_success','env_seed','state_estimation_reward','transition_prediction_reward','format_correct_rate']
wandb_checks={k:dict(raw_mean=statistics.fmean(r[k] for r in old.values()),wandb_value=w['val-aux/sokoban/'+k+'/mean@1']) for k in wandb_fields}
assert all(abs(v['raw_mean']-v['wandb_value'])<1e-12 for v in wandb_checks.values())

spec=importlib.util.spec_from_file_location('fa',Path(__file__).resolve().parents[1]/'analyze.py')
fa=importlib.util.module_from_spec(spec);spec.loader.exec_module(fa)
hist_records={r['seed']:r for p in (REPLAY/'historical_episodes').glob('*.json') for r in [json.loads(p.read_text())]}
new_records={r['seed']:r for p in (CURRENT/'episodes').glob('*.json') for r in [json.loads(p.read_text())]}
assert hist_records.keys()==new_records.keys()==old.keys()
rows=[];cases=[]
for seed in sorted(old):
    h,n=hist_records[seed],new_records[seed]
    assert h['initial']==n['initial']
    fa.analyze_episode(h);fa.analyze_episode(n)
    ht,nt=split_turns(old[seed]['output']),split_turns(new[seed]['output'])
    assert len(ht)==len(h['events']) and len(nt)==len(n['events'])
    ha=[e['executed_actions'] for e in h['events']]
    na=[e['executed_actions'] for e in n['events']]
    b=fa.board_for(tuple(tuple(r) for r in n['initial']['fixed']))
    row=dict(seed=seed,historical_success=h['success'],independent_success=n['success'],
        historical_turns=len(ht),independent_turns=len(nt),initial_distance=b.distance(b.state(n['initial']['state'])),
        text_prompt_identical=True,initial_replayed_map_identical=True,
        first_response_identical=ht[0].strip()==nt[0].strip(),full_output_identical=old[seed]['output']==new[seed]['output'],
        first_executed_actions_identical=ha[0]==na[0],action_sequences_identical=ha==na,
        historical_actions=ha,independent_actions=na)
    rows.append(row)
    if h['success']!=n['success']:
        cases.append(dict(**row,initial=n['initial'],historical_responses=ht,independent_responses=nt))

old_turns={(r['seed'],r['turn']):r for r in old_floor['turns']}
new_turns={(r['seed'],r['turn']):r for r in new_floor['turns']}
shared=old_turns.keys() & new_turns.keys()
same_state_pairs=[]
for seed,k in sorted(shared):
    he=hist_records[seed]['events'][k];ne=new_records[seed]['events'][k]
    if he['before']['state']==ne['before']['state']:
        same_state_pairs.append(dict(seed=seed,turn=k,history_equal=all(hist_records[seed]['events'][i]['final']['text'].strip()==new_records[seed]['events'][i]['final']['text'].strip() for i in range(k)),historical_perception_f1=old_turns[seed,k]['m_perc'],independent_perception_f1=new_turns[seed,k]['m_perc']))

def describe(floor):
    s=floor['summary'];rows=floor['turns'];changed=[r for r in rows if r['changed']]
    return dict(episodes=s['episodes'],turns=s['turns'],perception_f1=s['perception']['model'],prediction_f1=s['prediction']['model'],copy_perception_f1=s['prediction']['copy_own_perception'],prediction_gain_over_copy=s['prediction']['model']-s['prediction']['copy_own_perception'],changed_turns=len(changed),changed_prediction_f1=statistics.fmean(r['m_pred'] for r in changed),changed_copy_perception_f1=statistics.fmean(r['copy_own_perc_pred'] for r in changed),first_turn_perception_f1=statistics.fmean(r['m_perc'] for r in rows if r['turn']==0))

pair_counts=Counter((r['historical_success'],r['independent_success']) for r in rows)
summary=dict(status='full-log scoring reconciliation passed; generation discrepancy root cause unresolved',
    historical_run='qx6hyfqc',historical_checkpoint_step=100,
    historical_source_directory='checkpoint_export/eval_step100',
    historical_successes=sum(r['traj_success'] for r in old.values()),independent_successes=sum(r['traj_success'] for r in new.values()),
    historical=describe(old_floor),independent=describe(new_floor),
    old_scoring_result_reproduced=True,independent_analysis_reproduced_with_same_scorer=True,
    replay_checks={'historical':256,'independent':256,'outcomes_match_raw_logs':True,'initial_replayed_grids_identical':256},
    text_prompts_identical=256,first_response_differences=sum(not r['first_response_identical'] for r in rows),
    first_action_differences=sum(not r['first_executed_actions_identical'] for r in rows),
    full_output_identical=sum(r['full_output_identical'] for r in rows),
    action_sequence_differences=sum(not r['action_sequences_identical'] for r in rows),
    outcome_pairs={'both_success':pair_counts[True,True],'both_failure':pair_counts[False,False],'historical_failure_independent_success':pair_counts[False,True],'historical_success_independent_failure':pair_counts[True,False]},
    changed_outcome_seeds=[r['seed'] for r in cases],changed_outcome_initial_distance=dict(Counter(r['initial_distance'] for r in cases)),
    all_changed_outcomes_diverge_at_first_response=all(not r['first_response_identical'] for r in cases),
    wandb_aggregate_checks=wandb_checks, new_gpu_inference_calls=0,
    implications=['Both reported numeric sets are reproducible from their respective logs with the same scorer.','The discrepancy is present in generated responses, including the first turn, rather than only the scoring/averaging formula.','Do not count the 13 additional baseline successes as gains from D1 or O.','Use the independent B/D1/O evaluation consistently in the extension table and label historical training validation separately.','The old near-zero prediction gain over copying and new small positive gain belong to different trajectory sets.'],
    remaining_unknowns=['Why training-time rollout and independently loaded checkpoint generate different responses: weight synchronization/export, engine/batching/numeric behavior or code differences remain unisolated.','Historical full JSONL omits images; 32 W&B sample screenshots were checked previously. The full replay validates seed-based map reconstruction and scoring, not every historical image delivered to the model.'])
dump('summary.json',summary);dump('changed_outcome_cases.json',cases);dump('same_state_pairs.json',same_state_pairs)
with (OUT/'paired_episodes.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
    writer.writerows({k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()} for r in rows)
