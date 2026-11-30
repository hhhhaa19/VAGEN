"""Analyze the prespecified 5-turn B/D1/O supplement without modifying rules."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,sys

ROOT=Path(__import__('os').environ['VAGEN_FA_RAW_ROOT'])
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analyze import analyze_run,analyze_episode,csv_write
from compare import compare,load

RAW=ROOT/'work/supplement_5turn/download/results/newprompt'
OUT=ROOT/'outputs/supplement_5turn'
OUT.mkdir(parents=True,exist_ok=True)
summaries={};runs={};records={};oldrecords={};budgets={};manifests={};selections={}
for setting in ['B','D1','O']:
    candidates=[p.parent for p in (RAW/setting).glob('*/COMPLETE.json')]
    assert len(candidates)==1,(setting,candidates)
    run=candidates[0];runs[setting]=run
    complete=json.loads((run/'COMPLETE.json').read_text())
    m=json.loads((run/'manifest.json').read_text());manifests[setting]=m
    records[setting]=load(run)
    assert len(records[setting])==256 and all(r['max_turns']==5 and r['setting']==setting for r in records[setting].values())
    summaries[setting]=analyze_run(run,OUT/setting)
    shutil_names=['manifest.json','COMPLETE.json']
    for n in shutil_names:(OUT/setting/n).write_bytes((run/n).read_bytes())
    oldrun=next((ROOT/f'work/quest/final_runs/newprompt/{setting}').glob('attempt_*'))
    old=load(oldrun);oldrecords[setting]=old
    oldmanifest=json.loads((oldrun/'manifest.json').read_text())
    for k in ['prompt_sha256','harness_sha256','checkpoint','weight_files']:
        assert m[k]==oldmanifest[k],(setting,k)
    assert set(old)==set(records[setting])
    rows=[]
    for seed in sorted(old):
        x,y=old[seed],records[setting][seed]
        assert x['initial']==y['initial'],(setting,seed,'map mismatch')
        a,b=x['events'],y['events'][:len(x['events'])]
        text_same=len(a)==len(b) and all(ex['final']['text']==ey['final']['text'] and ex['draft']['text']==ey['draft']['text'] and ex['note']==ey['note'] for ex,ey in zip(a,b))
        action_same=len(a)==len(b) and all(ex['executed_actions']==ey['executed_actions'] for ex,ey in zip(a,b))
        map_same=len(a)==len(b) and all(ex['before']['state']==ey['before']['state'] and ex['after']['state']==ey['after']['state'] for ex,ey in zip(a,b))
        kind='both_success' if x['success'] and y['success'] else 'three_only' if x['success'] else 'five_only' if y['success'] else 'both_fail'
        rows.append(dict(setting=setting,seed=seed,outcome=kind,three_success=x['success'],five_success=y['success'],prefix_text_same=text_same,prefix_actions_same=action_same,prefix_maps_same=map_same,three_turns=x['turns'],five_turns=y['turns']))
        if x['success']!=y['success']:selections[(setting,seed)]='changed outcome versus 3-turn '+kind
    budgets[setting]={'counts':dict(Counter(r['outcome'] for r in rows)),'prefix_text_same':sum(r['prefix_text_same'] for r in rows),'prefix_actions_same':sum(r['prefix_actions_same'] for r in rows),'prefix_maps_same':sum(r['prefix_maps_same'] for r in rows),'rows':rows}
    csv_write(OUT/f'budget_pairs_{setting}.csv',rows)
paired={}
for setting in ['D1','O']:
    p=compare(runs['B'],runs[setting]);paired[setting]=p
    (OUT/f'paired_{setting}.json').write_text(json.dumps(p,indent=2))
    for row in p['rows']:
        if row['outcome'] in ['method_only','baseline_only']:
            selections[(setting,row['seed'])]='changed outcome versus 5-turn B: '+row['outcome']
            selections[('B',row['seed'])]='paired baseline for '+setting

rows=[]
for setting,s in summaries.items():
    old=json.loads((ROOT/f'outputs/final_analysis/newprompt/{setting}/summary.json').read_text())
    row=dict(setting=setting,turns=5,episodes=256,successes=s['successes'],success_rate=s['success_rate'],three_turn_successes=old['successes'],perception_f1=s['perception_f1'],prediction_f1=s['prediction_f1'],**s['funnel'],completion_tokens=s['tokens']['completion_tokens'],completion_delta_vs_B=s['tokens']['completion_tokens']-summaries['B']['tokens']['completion_tokens'])
    rows.append(row)
csv_write(OUT/'results.csv',rows)

# Directly review every outcome change; also retain previous mechanism examples.
for setting,seed in [('B',10028),('D1',11679),('O',11378),('B',11436),('B',11080)]:
    selections.setdefault((setting,seed),'previous mechanism example, 5-turn follow-up')
selections.setdefault(('B',11897),'only 5-turn B SLOW case; inspect remaining solvability')
reviewdir=OUT/'review_packets';reviewdir.mkdir(exist_ok=True)
legend={0:'#',1:' ',2:'.',3:'*',4:'$',5:'@'}
def board(s):return '\n'.join(''.join(legend[v] for v in row) for row in s['state'])
packets=[]
for (setting,seed),why in sorted(selections.items()):
    rec=records[setting][seed];s,ts,aa=analyze_episode(rec)
    txt=[f'{setting} seed={seed} selected={why}', 'INITIAL\n'+board(rec['initial'])]
    for e in rec['events']:
        txt += [f'TURN {e["turn"]+1}: actions={e["executed_actions"]}; note={e["note"]}', 'DRAFT\n'+e['draft']['text'],'FINAL\n'+e['final']['text'],'AFTER\n'+board(e['after'])]
    txt += [f'LOGGED SUCCESS: {rec["success"]}']
    name=f'{setting}_{seed}.txt';(reviewdir/name).write_text('\n'.join(txt))
    packets.append(dict(setting=setting,seed=seed,selection=why,file=name,summary=s))
(OUT/'review_selection.json').write_text(json.dumps(packets,indent=2))
summary={'protocol':'Post-hoc diagnostic supplement. Same checkpoint, training prompt, harness, initial maps and greedy single-H100 setup; turn limit changed 3 to 5. No training or parser changes. Not a new untouched test set.','summaries':summaries,'budget_comparison':budgets,'paired':paired,'case_review_count':len(packets),'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).resolve().parents[1]/'analyze.py',Path(__file__).resolve().parents[1]/'compare.py']}}
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({'results':rows,'budget':{k:{a:b for a,b in v.items() if a!='rows'} for k,v in budgets.items()},'paired':{k:v['paired_counts'] for k,v in paired.items()},'review_cases':len(packets)},indent=2))
