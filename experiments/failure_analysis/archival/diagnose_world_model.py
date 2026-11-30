"""Exploratory diagnostics of already collected B trajectories; no model calls.

Tests whether prediction adds value over copying current perception, separates
relation-changing transitions, and measures first-turn description/state pairing.
The pairing diagnostic is observational, not a causal image-ablation experiment.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import random
import statistics
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fa', HERE.parent/'analyze.py')
fa=importlib.util.module_from_spec(spec);spec.loader.exec_module(fa)

def key(rel):
    return tuple(rel[x][i] for x in ('box','target') for i in (0,1))

@lru_cache(maxsize=200000)
def score(text,truth):
    return fa.spatial_f1(text,{'box':truth[:2],'target':truth[2:]})

def canonical(truth):
    vv={'above':'above','below':'below','same':'in the same row'}
    hh={'left':'left','right':'right','same':'in the same column'}
    return ', and '.join('the '+obj+' is '+vv[truth[obj][0]]+' and '+hh[truth[obj][1]]+' of the player' for obj in ('box','target'))

def mean(vals):return statistics.fmean(vals) if vals else None

def bootstrap(rows,seed=9761):
    groups=defaultdict(list)
    for row in rows:groups[row['seed']].append(row['prediction_gain_over_copy'])
    entries=[(sum(v),len(v)) for v in groups.values()]
    if not entries:return None
    rng=random.Random(seed);draws=[]
    for _ in range(1000):
        sample=rng.choices(entries,k=len(entries))
        draws.append(sum(x[0] for x in sample)/sum(x[1] for x in sample))
    draws.sort()
    return [draws[24],draws[974]]

def aggregate(rows):
    return dict(turns=len(rows),episodes=len({r['seed'] for r in rows}),
                model_prediction_f1=mean([r['prediction_f1'] for r in rows]),
                copy_own_perception_f1=mean([r['copy_perception_f1'] for r in rows]),
                true_state_persistence_f1=mean([r['truth_persistence_f1'] for r in rows]),
                prediction_gain_over_copy=mean([r['prediction_gain_over_copy'] for r in rows]),
                episode_cluster_bootstrap_95pct=bootstrap(rows),
                better_than_copy=sum(r['prediction_gain_over_copy']>1e-12 for r in rows),
                worse_than_copy=sum(r['prediction_gain_over_copy']< -1e-12 for r in rows),
                equal_to_copy=sum(abs(r['prediction_gain_over_copy'])<=1e-12 for r in rows),
                complete_perception=sum(r['perception_complete'] for r in rows),
                complete_prediction=sum(r['prediction_complete'] for r in rows),
                complete_pair=sum(r['complete_pair'] for r in rows),
                same_complete_relations=sum(r['same_complete_relations'] for r in rows))

def grounding(recs):
    bydiff=defaultdict(list)
    for rec in recs:
        event=rec['events'][0]
        b=fa.board_for(tuple(tuple(r) for r in rec['initial']['fixed']))
        distance=b.distance(b.state(rec['initial']['state']))
        bydiff[distance].append(dict(seed=rec['seed'],text=event['final']['perception'] or '',truth=key(event['before']['relations'])))
    out=[]
    for difficulty,rows in sorted(bydiff.items()):
        n=len(rows)
        observed=mean([score(r['text'],r['truth']) for r in rows])
        # Expected score after randomly reassigning text to the maps in the same
        # initial-distance stratum. Every off-diagonal pair is enumerated.
        mismatched=mean([score(a['text'],b['truth']) for i,a in enumerate(rows) for j,b in enumerate(rows) if i!=j])
        texts=Counter(r['text'] for r in rows)
        truth_counts=Counter(r['truth'] for r in rows)
        out.append(dict(initial_distance=difficulty,episodes=n,observed_f1=observed,
                        mismatched_within_difficulty_f1=mismatched,
                        pairing_gap=observed-mismatched if mismatched is not None else None,
                        distinct_texts=len(texts),distinct_true_relations=len(truth_counts),
                        top_text_count=texts.most_common(1)[0][1]))
    return out

def analyze(root,out):
    summaries={};all_rows=[];source_hashes={};cases=[]
    for model in ('main400','newprompt','a100_default'):
        completions=list((root/model/'B').glob('attempt_*/COMPLETE.json'))
        assert len(completions)==1
        run=completions[0].parent
        recs=[]
        for p in sorted((run/'episodes').glob('*.json')):
            source_hashes[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
            recs.append(json.loads(p.read_text()))
        assert len(recs)==256 and len({r['seed'] for r in recs})==256
        rows=[]
        for rec in recs:
            # Independently replay the state transitions before computing scores.
            fa.analyze_episode(rec)
            for e in rec['events']:
                assert e['executed'] and not e['env_error']
                before=e['before']['relations'];after=e['after']['relations'];final=e['final']
                pc=final['perception_parsed'];pd=final['prediction_parsed']
                model_score=score(final['prediction'] or '',key(after))
                copy_score=score(final['perception'] or '',key(after))
                true_persist=score(canonical(before),key(after))
                assert score(canonical(before),key(before))==1
                row=dict(model=model,seed=rec['seed'],turn=e['turn'],
                         relation_changed=key(before)!=key(after),grid_changed=e['before']['state']!=e['after']['state'],
                         perception_f1=score(final['perception'] or '',key(before)),prediction_f1=model_score,
                         copy_perception_f1=copy_score,truth_persistence_f1=true_persist,
                         prediction_gain_over_copy=model_score-copy_score,
                         perception_complete=pc is not None,prediction_complete=pd is not None,
                         complete_pair=pc is not None and pd is not None,
                         same_complete_relations=pc is not None and pd is not None and pc==pd,
                         perception_correct=pc==before,prediction_correct=pd==after)
                rows.append(row)
                if model=='newprompt' and row['relation_changed']:
                    cases.append(dict(seed=rec['seed'],turn=e['turn'],before=before,after=after,
                                      perception=final['perception'],prediction=final['prediction'],
                                      actions=e['executed_actions'],gain=model_score-copy_score))
        all_rows.extend(rows)
        partitions={'all':rows,'relations_changed':[r for r in rows if r['relation_changed']],
                    'relations_unchanged':[r for r in rows if not r['relation_changed']],
                    'changed_and_perception_correct':[r for r in rows if r['relation_changed'] and r['perception_correct']]}
        summaries[model]=dict(episodes=256,successes=sum(r['success'] for r in recs),
                             perception_f1=mean([r['perception_f1'] for r in rows]),
                             relation_change_rate=sum(r['relation_changed'] for r in rows)/len(rows),
                             partitions={k:aggregate(v) for k,v in partitions.items()},
                             first_turn_grounding_by_difficulty=grounding(recs))
    out.mkdir(parents=True,exist_ok=True)
    for filename,data in [('summary.json',summaries),('changed_transition_cases.json',cases),('source_sha256.json',source_hashes)]:
        (out/filename).write_text(json.dumps(data,indent=2))
    with (out/'turns.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    meta=dict(scope='Exploratory post-hoc diagnostics on existing B logs only',models=3,episodes=768,
              new_model_inference_calls=0,bootstrap_replicates=1000,bootstrap_unit='episode, retain all turns',
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              caveats=['No image intervention was performed; pairing gaps do not prove causal visual use.',
                       'Changed-transition subsets are selected by the policies; cross-model scores are not matched-state comparisons.',
                       'True-state persistence uses privileged state and is an offline diagnostic, not a deployable policy.',
                       'Scores use the original exact parser; unparseable predictions remain scored, not discarded.',
                       'Confidence intervals summarize this episode set; they do not resolve repeated-map or training-seed dependence.'])
    (out/'method.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(summaries,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();analyze(args.root,args.out)
