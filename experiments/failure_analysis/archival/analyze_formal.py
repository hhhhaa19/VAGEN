"""Enrich native environment replays, audit logged checks, apply frozen taxonomy."""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, re, sys, os
BASE=Path(os.environ['VAGEN_FA_RAW_ROOT'])
WORK=BASE/'work/ofull_team_20261129'
OUT=BASE/'outputs/team_final_analysis_20261129'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analyze import analyze_run, analyze_episode, spatial_f1, csv_write

def readlines(p,key):
    rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    result={int(r[key]):r for r in rows}
    assert len(rows)==len(result)==256
    return result
def norm(x):return None if x is None else {k:tuple(v) for k,v in x.items()}
def parse(text):
    from analyze import EXACT_PARSE
    found={}
    for x in EXACT_PARSE(text or ''):
        pair=(x['vertical_relation'],x['horizontal_relation'])
        if None in pair or x['object_id'] in found:return None
        found[x['object_id']]=pair
    return found if set(found)=={'box','target'} else None
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2))

summaries={};records={};audits=[];main=[];joint=[];uptake=[];comparisons=[];parities=[];detection=[]
for model,oldmodel in [('A_test','main400'),('B_test','newprompt')]:
    summaries[model]={};records[model]={}
    for setting in ('B','D1','Ofull','G','R'):
        src=WORK/'download'/model/setting
        logged=readlines(src/'verify.jsonl','seed');validation=readlines(src/'validation/0.jsonl','env_seed')
        native={int(r['seed']):r for p in (WORK/'native_replay'/model/setting/'episodes').glob('*.json') if (r:=json.loads(p.read_text()))}
        assert set(logged)==set(validation)==set(native)
        records[model][setting]=native
        counters=Counter();u=[];kinds=Counter();shadow=Counter();allpredwrong=0
        run=WORK/'enriched'/model/setting
        for seed,r in native.items():
            stats=logged[seed];d=validation[seed]
            assert len(r['events'])==stats['turns']==len(stats['turn_log'])
            assert r['success']==bool(stats['success'])==bool(d['traj_success'])
            r.update(completion_tokens=stats['gen_tokens'],checked=stats['checked'],calls=stats['calls'])
            percounts=Counter()
            for e,t in zip(r['events'],stats['turn_log']):
                assert e['turn']+1==t['turn']
                assert e['draft']['perception']==t['perception']
                assert e['draft']['actions']==t['actions_first']
                # The team's field is the submitted answer, not the environment's
                # accepted directions (e.g. "right right" is submitted but invalid).
                assert e['final']['actions']==t['actions_executed']
                accepted=[a for a in e['final']['actions'] if a in ('up','down','left','right')][:r['max_actions_per_turn']]
                assert e['executed_actions']==accepted
                counters['submitted_invalid_action_turns']+=e['final']['actions']!=accepted
                assert e['previous_prediction']==t['prediction']
                assert (e['note'] is not None)==t['retried']
                assert bool(e['repeats_ineffective'])==bool(t['repeat'])
                if t['retried']:assert e['final']['perception']==t['perception_after_retry']
                if t.get('no_effect') is not None:
                    assert t['no_effect']==bool(e['same_image'] and e['final']['actions'])
                p,q,truth=map(norm,(e['previous_prediction_parsed'],e['draft']['perception_parsed'],e['before']['relations']))
                comparable=p is not None and q is not None
                pw=p is not None and p!=truth;qw=q is not None and q!=truth
                expected=False;checked=False
                if e['turn']:
                    if setting=='G':expected=True;checked=comparable
                    if setting=='R':checked=bool(e['previous_ineffective_actions']);expected=checked and e['draft']['actions']==e['previous_ineffective_actions']
                    if setting=='D1':checked=comparable;expected=comparable and p!=q
                    if setting=='Ofull':checked=p is not None or q is not None;expected=pw or qw
                assert expected==t['retried'],(model,setting,seed,t['turn'],'trigger')
                assert checked==t['checked'],(model,setting,seed,t['turn'],'check')
                e['checked']=checked;e['check_reason']='independently_audited_team_'+setting
                counters['turns']+=1;counters['checked']+=checked;counters['notes']+=expected
                if e['turn']:
                    if p is None and q is None:category='both_unparseable'
                    elif pw and qw:category='both_wrong'
                    elif pw:category='prediction_wrong_only'
                    elif qw:category='perception_wrong_only'
                    else:category='no_detectable_error'
                    kinds[category]+=1
                    if comparable:
                        fire=p!=q
                        shadow['TP' if fire and pw else 'FP' if fire else 'FN' if pw else 'TN']+=1
                    if setting=='Ofull' and checked:
                        percounts['prediction_wrong']+=pw;percounts['perception_wrong']+=qw;percounts['both_wrong']+=pw and qw
                        percounts['d1_comparable']+=comparable
                        if comparable:
                            percounts['d1_fires']+=p!=q
                            percounts['d1_false_alarm']+=p!=q and not pw
                            percounts['d1_missed']+=pw and p==q
                if expected:
                    if setting=='Ofull':
                        m=re.search(r'The true state now is: "([^"]+)"',e['note'])
                        assert m and parse(m.group(1))==truth
                        counters['truth_notes_matched']+=1
                    a=spatial_f1(e['draft']['perception'],truth);b=spatial_f1(e['final']['perception'],truth)
                    u.append(dict(model=model,setting=setting,seed=seed,turn=e['turn']+1,category=category,
                      draft_f1=a,final_f1=b,draft_full_correct=q==truth,
                      final_full_correct=norm(e['final']['perception_parsed'])==truth,
                      actions_changed=e['draft']['actions']!=e['final']['actions']))
            if setting=='Ofull':
                for key in ['prediction_wrong','perception_wrong','both_wrong','d1_comparable','d1_fires','d1_false_alarm','d1_missed']:
                    assert percounts[key]==stats[key],(model,seed,key,percounts[key],stats[key])
            dump(run/'episodes'/f'seed_{seed}.json',r)
        summary=analyze_run(run,OUT/'analysis'/model/setting)
        summaries[model][setting]=summary
        assert counters['checked']==sum(r['checked'] for r in logged.values())
        assert counters['notes']==sum(r['retries'] for r in logged.values())
        audits.append(dict(model=model,setting=setting,episodes=256,status='passed',**counters))
        for kind,n in sorted(kinds.items()):joint.append(dict(model=model,setting=setting,category=kind,turns=n))
        for r in u:
            e=native[r['seed']]['events'][r['turn']-1]
            _,ts,_=analyze_episode(native[r['seed']]);t=ts[r['turn']-1]
            r.update(revision_quality=t['revision_quality'],action_quality=t['action_quality'],solvable_before=t['d_before'] is not None,
                     draft_distance=t['draft_distance'],final_distance=t['d_after'],remaining_action_budget=t['remaining_action_budget'])
        uptake.extend(u)
        if setting in ('D1','Ofull'):
            detection.append(dict(model=model,trajectory=setting,measure='actual_D1' if setting=='D1' else 'hypothetical_D1_on_Ofull_trajectory',
                **{k:shadow[k] for k in ('TP','FP','FN','TN')},comparable=sum(shadow.values()),
                precision=shadow['TP']/(shadow['TP']+shadow['FP']) if shadow['TP']+shadow['FP'] else None,
                recall=shadow['TP']/(shadow['TP']+shadow['FN']) if shadow['TP']+shadow['FN'] else None))
        note_count=len(u)
        main.append(dict(model=model,setting=setting,episodes=256,successes=summary['successes'],success_rate=summary['success_rate'],
          turns=3,**summary['funnel'],perception_f1=summary['perception_f1'],prediction_f1=summary['prediction_f1'],
          completion_tokens=summary['tokens']['completion_tokens'],
          perception_f1_improved=sum(r['final_f1']>r['draft_f1'] for r in u),
          perception_f1_worsened=sum(r['final_f1']<r['draft_f1'] for r in u),
          perception_after_note_fully_correct=sum(r['final_full_correct'] for r in u),
          corrected_to_fully_correct=sum(r['final_full_correct'] and not r['draft_full_correct'] for r in u)))
        # Prior independent batch parity, only for settings already run there.
        oldpath=BASE/'work/quest/final_runs'/oldmodel/setting
        runs=[p for p in oldpath.glob('attempt_*') if (p/'COMPLETE.json').exists()]
        if runs:
            assert len(runs)==1
            old=readlines(runs[0]/'validation/0.jsonl','env_seed')
            oldrec={r['seed']:r for p in (runs[0]/'episodes').glob('*.json') if (r:=json.loads(p.read_text()))}
            counts=Counter()
            for seed in native:
                counts['text_prompt_identical']+=old[seed]['input']==validation[seed]['input']
                counts['full_output_identical']+=old[seed]['output']==validation[seed]['output']
                counts['initial_map_identical']+=oldrec[seed]['initial']==native[seed]['initial']
                counts['actions_identical']+=[e['executed_actions'] for e in oldrec[seed]['events']]==[e['executed_actions'] for e in native[seed]['events']]
            parities.append(dict(model=model,setting=setting,episodes=256,**counts))
    baseline=records[model]['B']
    for setting,recs in records[model].items():
        if setting=='B':continue
        transitions=Counter();divergences=[]
        for seed,r in recs.items():
            b=baseline[seed]
            eb,_,_=analyze_episode(b);er,_,_=analyze_episode(r)
            transitions[eb['failure_type'],er['failure_type']]+=1
            first_note=next((e['turn'] for e in r['events'] if e['note']),len(r['events']))
            assert all(b['events'][i]['final']['text'].strip()==r['events'][i]['draft']['text'].strip() for i in range(first_note+1) if i<len(r['events']) and i<len(b['events'])),(model,setting,seed,'pre-feedback divergence')
        comparisons.append(dict(model=model,setting=setting,baseline='B',episodes=256,
          both_success=sum(r['success'] and baseline[s]['success'] for s,r in recs.items()),
          rescued=sum(r['success'] and not baseline[s]['success'] for s,r in recs.items()),
          lost=sum(not r['success'] and baseline[s]['success'] for s,r in recs.items()),
          both_fail=sum(not r['success'] and not baseline[s]['success'] for s,r in recs.items()),
          failure_transitions=[dict(before=a,after=b,episodes=n) for (a,b),n in sorted(transitions.items())],
          pre_feedback_text_parity='passed'))
for name,data in [('summaries',summaries),('replay_audit',audits),('paired_comparisons',comparisons),('prior_batch_parity',parities),('detection_scope',detection)]:dump(OUT/(name+'.json'),data)
for name,data in [('main_results',main),('feedback_uptake',uptake),('joint_error_status',joint),('detection_scope',detection)]:csv_write(OUT/(name+'.csv'),data)
dump(OUT/'source_sha256.json',{str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).resolve().parents[1]/'analyze.py',*sorted((WORK/'download').rglob('*.jsonl'))]})
print(json.dumps({'groups':len(audits),'episodes':sum(r['episodes'] for r in audits),'all_audits':'passed','main':main,'detection_scopes':detection,'parity':parities},ensure_ascii=False,indent=2))
