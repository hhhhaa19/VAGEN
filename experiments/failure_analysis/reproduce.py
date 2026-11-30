"""Reproduce paired outcomes and replay diagnostics from the small public archive.

Python standard library only. This command never loads model weights or submits jobs.
The archive contains derived events, not original model text; stored F1 values are
aggregated, while state transitions, shortest paths and classifications are rerun.
"""
import argparse,csv,gzip,hashlib,json
from collections import Counter
from pathlib import Path
from analyze import analyze_episode

ROOT=Path(__file__).resolve().parent

def run(out):
    manifest=json.loads((ROOT/'data/manifest.json').read_text()); groups={}; summaries=[]; paired=[]
    for spec in manifest['groups']:
        p=ROOT/spec['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==spec['sha256'],p
        rows=[json.loads(l) for l in gzip.decompress(p.read_bytes()).decode().splitlines()]
        assert len(rows)==spec['episodes']==len({r['seed'] for r in rows})
        groups[spec['group']]={r['seed']:r for r in rows}; eps=[];turns=[];count=Counter();scores=[]
        for rec in rows:
            ep,ts,actions=analyze_episode(rec);eps.append(ep);turns.extend(ts)
            for e,t in zip([e for e in rec['events'] if e['executed']],ts):
                scores.append(e['stored_spatial_f1'])
                if e['note'] is not None:
                    # Compare directions accepted by the environment, not raw answer strings.
                    draft=[a for a in e['draft']['actions'] if a in ('up','down','left','right')][:rec['max_actions_per_turn']]
                    changed=draft!=e['executed_actions'];count['accepted_changes']+=changed
                    count['better_revisions']+=changed and t['revision_quality']=='better'
                    count['worse_revisions']+=changed and t['revision_quality']=='worse'
                    count['forward_progress_revisions']+=changed and t['revision_quality']=='better' and t['action_quality']=='better'
                if spec['phase']=='formal' and rec['setting'] in ('D1','Ofull') and e['turn']>0:
                    p=e['previous_prediction_parsed'];q=e['draft']['perception_parsed'];truth=e['before']['relations']
                    expected=(p is not None and q is not None and p!=q) if rec['setting']=='D1' else ((p is not None and p!=truth) or (q is not None and q!=truth))
                    assert expected==(e['note'] is not None),(spec['group'],rec['seed'],e['turn'])
        comparable=[t for t in turns if t['comparable']]
        detection=Counter(t['detection'] for t in comparable) if spec['setting']=='D1' else {}
        summary=dict(group=spec['group'],phase=spec['phase'],episodes=len(rows),successes=sum(e['success'] for e in eps),max_turns=spec['max_turns'],replay_matches=len(eps),failure_types=dict(Counter(e['failure_type'] for e in eps)),opportunities=sum(t['opportunity'] for t in turns),comparable=len(comparable),notes=sum(t['note_inserted'] for t in turns),**dict(count),detection=dict(detection),stored_perception_f1=sum(s['perception'] for s in scores)/len(scores),stored_prediction_f1=sum(s['prediction'] for s in scores)/len(scores))
        summaries.append(summary)
    for name,recs in groups.items():
        if not name.startswith('formal_') or name.endswith('_B'):continue
        baseline=groups[name.rsplit('_',1)[0]+'_B'];assert set(recs)==set(baseline)
        for seed,r in recs.items():assert r['initial']==baseline[seed]['initial']
        paired.append(dict(group=name,rescued=sum(r['success'] and not baseline[s]['success'] for s,r in recs.items()),lost=sum(not r['success'] and baseline[s]['success'] for s,r in recs.items()),both_success=sum(r['success'] and baseline[s]['success'] for s,r in recs.items()),both_fail=sum(not r['success'] and not baseline[s]['success'] for s,r in recs.items())))
    # Check against the archived formal analysis, independently of new aggregates.
    reference={r['model']+'_'+r['setting']:r for r in csv.DictReader((ROOT/'results/main_results.csv').open())}
    for s in summaries:
        if s['phase']!='formal':continue
        ref=reference[s['group'].removeprefix('formal_')]
        assert s['successes']==int(ref['successes']);assert s['notes']==int(ref['notes'])
        assert abs(s['stored_perception_f1']-float(ref['perception_f1']))<1e-10
        assert abs(s['stored_prediction_f1']-float(ref['prediction_f1']))<1e-10
    assert all(p['rescued']==p['lost']==0 and p['both_success']==125 for p in paired)
    b=next(s for s in summaries if s['group']=='formal_B_test_Ofull')
    assert (b['notes'],b['accepted_changes'],b['better_revisions'],b['forward_progress_revisions'])==(247,13,5,2)
    d=next(s for s in summaries if s['group']=='formal_B_test_D1');assert d['detection']=={'TP':32,'FP':0,'FN':222,'TN':41} or {k:d['detection'].get(k,0) for k in ('TP','FP','FN','TN')}=={'TP':32,'FP':0,'FN':222,'TN':41}
    wm=list(csv.DictReader((ROOT/'results/world_model_turns.csv').open()))
    wm_summary=json.loads((ROOT/'results/world_model_summary.json').read_text())
    for model in wm_summary:
        selected=[r for r in wm if r['model']==model]
        assert selected
        for column,key in [('prediction_f1','model_prediction_f1'),('copy_perception_f1','copy_own_perception_f1')]:
            mean=sum(float(r[column]) for r in selected)/len(selected)
            assert abs(mean-wm_summary[model]['partitions']['all'][key])<1e-10
    cases=json.loads((ROOT/'data/case_reviews.json').read_text())['cases']
    for case in cases:
        assert case['seed'] in groups[case['group']]
        if case.get('source_sha256'):assert case['source_sha256']==groups[case['group']][case['seed']]['source_sha256'],case['case_id']
        label=analyze_episode(groups[case['group']][case['seed']])[0]['failure_type']
        if case.get('label'):assert label==case['label'],case
    out.mkdir(parents=True,exist_ok=True)
    (out/'reproduced_results.json').write_text(json.dumps({'groups':summaries,'paired_comparisons':paired},indent=2))
    receipt=dict(status='passed',groups=len(groups),episode_evaluations=sum(len(v) for v in groups.values()),unique_test_maps=len(set().union(*(set(v) for v in groups.values()))),case_records_checked=len(cases),formal_pairwise_comparisons=len(paired),gpu_required=False,scope='Transitions, outcomes, failure taxonomy, paired comparisons and stored-score aggregation. Does not rerun model generation or recompute text parsing from omitted original text.')
    (out/'reproduction_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'reproduced');run(p.parse_args().out)
