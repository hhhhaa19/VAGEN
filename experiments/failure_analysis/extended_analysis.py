"""Additional descriptive tables; never changes the frozen failure taxonomy."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
from analyze import analyze_episode,csv_write,relation_status


def load(path):
    return {r['seed']:r for p in (path/'episodes').glob('seed_*.json') if (r:=json.loads(p.read_text()))}


def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    records={}
    for model in ('newprompt','main400','a100_default'):
        records[model]={}
        for setting in ('B','G','R','D1','O'):
            runs=[p for p in (root/model/setting).glob('attempt_*') if (p/'COMPLETE.json').exists()]
            if not runs:continue
            assert len(runs)==1, 'Select one completed attempt per setting before analysis'
            records[model][setting]=load(runs[0])
    association=[];stratified=[];transitions=[];coverage=[];joint=[];cost=[];overlap=[];divergences=[]
    audits=[]
    for model,settings in records.items():
        if 'B' not in settings:continue
        episodes={};turns={}
        for setting,rs in settings.items():
            analyzed=[analyze_episode(r) for r in rs.values()]
            episodes[setting]={e['seed']:e for e,_,_ in analyzed}
            turns[setting]=[t for _,ts,_ in analyzed for t in ts]
            # Independently reconstruct trigger decisions from the saved inputs.
            trigger_errors=[]
            for rec in rs.values():
                for e in rec['events']:
                    p=e['previous_prediction_parsed'];q=e['draft']['perception_parsed']
                    normalize=lambda d:{k:tuple(v) for k,v in d.items()} if d is not None else None
                    p,q,truth=map(normalize,(p,q,e['before']['relations']))
                    expected=False
                    if e['turn']:
                        if setting=='G':expected=True
                        elif setting=='R':expected=bool(e['previous_ineffective_actions'] and e['draft']['actions']==e['previous_ineffective_actions'])
                        elif setting=='D1':expected=p is not None and q is not None and p!=q
                        elif setting=='O':expected=p is not None and p!=truth
                    if (e['note'] is not None)!=expected:
                        trigger_errors.append([rec['seed'],e['turn']])
            assert not trigger_errors,(model,setting,trigger_errors)
            audits.append(dict(model=model,setting=setting,episodes=len(rs),trigger_reconstruction='passed'))
            co=Counter((e['events'].get('DEADLOCK',0)>0,e['events'].get('REPEAT',0)>0) for e in episodes[setting].values())
            for (deadlock,repeat),n in sorted(co.items()):overlap.append(dict(model=model,setting=setting,deadlock=deadlock,repeat=repeat,episodes=n))
            for status in ('correct','wrong','unparseable'):
                selected=[t for t in turns[setting] if t['final_perception']==status]
                c=Counter(t['action_quality'] for t in selected)
                association.append(dict(model=model,setting=setting,perception=status,improved=c['better'],not_improved=c['same']+c['worse'],same=c['same'],worse=c['worse']))
            groups=defaultdict(Counter)
            for t in turns[setting]:groups[(t['initial_distance'],t['turn'],t['final_perception'])][t['action_quality']]+=1
            for (difficulty,turn,status),c in sorted(groups.items()):
                stratified.append(dict(model=model,setting=setting,initial_distance=difficulty,turn=turn,perception=status,improved=c['better'],same=c['same'],worse=c['worse']))
            # O joint statuses are diagnostic only. Perception never gates O.
            if setting in ('D1','O'):
                counts=Counter((t['previous_prediction'],t['draft_perception'],t['note_inserted']) for t in turns[setting] if t['opportunity'])
                for (p,q,note),n in sorted(counts.items()):joint.append(dict(model=model,setting=setting,previous_prediction=p,current_draft_perception=q,note=note,turns=n))
            base=settings['B']
            retry=sum(r['retry_completion_tokens'] for r in rs.values())
            total=sum(r['completion_tokens'] for r in rs.values())
            total_base=sum(r['completion_tokens'] for r in base.values())
            prompt=sum(r['prompt_tokens'] for r in rs.values())
            prompt_base=sum(r['prompt_tokens'] for r in base.values())
            cost.append(dict(model=model,setting=setting,episodes=len(rs),completion_tokens=total,completion_per_episode=total/len(rs),extra_call_completion_tokens=retry,extra_call_prompt_tokens=sum(r['retry_prompt_tokens'] for r in rs.values()),completion_delta_vs_B=total-total_base,prompt_tokens=prompt,prompt_delta_vs_B=prompt-prompt_base))
            if setting=='B':
                ts=[t for t in turns[setting] if t['opportunity']]
                eligible_d=sum(t['comparable'] for t in ts)
                trigger_d=sum(e['previous_prediction_parsed'] is not None and e['draft']['perception_parsed'] is not None and e['previous_prediction_parsed']!=e['draft']['perception_parsed'] for rec in rs.values() for e in rec['events'] if e['executed'] and e['turn'])
                coverage.append(dict(model=model,opportunities=len(ts),D1_eligible=eligible_d,D1_would_trigger=trigger_d,O_eligible=sum(t['previous_prediction']!='unparseable' for t in ts),O_would_trigger=sum(t['previous_prediction']=='wrong' for t in ts)))
                continue
            assert set(base)==set(rs)
            counts=Counter((episodes['B'][seed]['failure_type'],episodes[setting][seed]['failure_type']) for seed in rs)
            for (before,after),n in sorted(counts.items()):transitions.append(dict(model=model,setting=setting,baseline_type=before,method_type=after,episodes=n))
            for seed,rec in rs.items():
                b=base[seed];first=None
                for x,y in zip(b['events'],rec['events']):
                    if x.get('final',{}).get('actions')!=y.get('final',{}).get('actions'):
                        first=y['turn'];break
                if first is not None:
                    e=rec['events'][first]
                    divergences.append(dict(model=model,setting=setting,seed=seed,first_action_divergence_turn=first,note_at_divergence=e['note'] is not None,baseline_success=b['success'],method_success=rec['success'],baseline_actions=b['events'][first]['final']['actions'],method_actions=e['final']['actions']))
    for name,rows in [('association_2x2',association),('association_stratified',stratified),('failure_transitions',transitions),('baseline_offline_coverage',coverage),('feedback_joint_status',joint),('token_costs',cost),('deadlock_repeat_overlap',overlap),('first_action_divergences',divergences)]:
        csv_write(out/(name+'.csv'),rows)
    (out/'trigger_audit.json').write_text(json.dumps(audits,indent=2))
    print(json.dumps(dict(groups=len(audits),trigger_audit='passed',association_rows=len(association),transition_rows=len(transitions))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.root,a.out)
