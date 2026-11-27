"""Publication/export figures from verified analysis JSON, never placeholder data."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS={'SUCCESS':'#208467','DEADLOCK':'#b94f4b','LOOP':'#e5a345','DRIFT':'#8067a3','SLOW':'#648fae','NO_ACTION':'#656b73','UNDETERMINED':'#c4c8cb'}
LABELS={'SUCCESS':'Success','DEADLOCK':'Deadlock','LOOP':'Repeated ineffective action','DRIFT':'No net progress','SLOW':'Progress, budget exhausted','NO_ACTION':'No executed action','UNDETERMINED':'Undetermined'}


def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)


def figures(root,out,title):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    names=[s for s in ('B','D1','O','G','R') if (root/s/'summary.json').exists()]
    summaries={s:json.loads((root/s/'summary.json').read_text()) for s in names}
    assert names
    fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained')
    bottom=np.zeros(len(names))
    for category,color in COLORS.items():
        vals=np.array([summaries[s]['failure_types'].get(category,0) for s in names])
        if not vals.any():
            continue
        ax.bar(names,vals,bottom=bottom,color=color,label=LABELS[category],width=.6)
        for i,v in enumerate(vals):
            if v:
                if v<10:
                    ax.annotate(str(v),xy=(i+.3,bottom[i]+v/2),xytext=(5,0),textcoords='offset points',ha='left',va='center',fontsize=10,color='#303030')
                else:
                    ax.text(i,bottom[i]+v/2,str(v),ha='center',va='center',fontsize=11,color='white' if category!='LOOP' else '#202020')
        bottom+=vals
    ax.set_ylabel('Episodes'); ax.set_title(title)
    ax.set_xlim(-.55,len(names)-.45)
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=10)
    save(fig,out,'outcomes')
    base=summaries.get('B')
    if base:
        difficulty=base['by_difficulty']; ds=sorted(difficulty,key=int)
        fig,ax=plt.subplots(figsize=(6.8,3.6),layout='constrained')
        fail=[difficulty[d]['failures'] for d in ds]; totals=[difficulty[d]['episodes'] for d in ds]
        ax.bar(ds,np.array(fail)/totals,color='#b94f4b',width=.65)
        for i,(f,n) in enumerate(zip(fail,totals)):
            ax.text(i,f/n+.025,f'{f}/{n}',ha='center',fontsize=11)
        ax.set_ylim(0,1.15); ax.set_yticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%'])
        ax.set_xlabel('Shortest solution length at reset (actions)');ax.set_ylabel('Failure rate')
        ax.set_title(title+' · baseline difficulty')
        save(fig,out,'difficulty')
    methods=[s for s in names if s!='B']
    if methods:
        fig,axes=plt.subplots(1,len(methods),figsize=(max(6,3.5*len(methods)),4.3),squeeze=False,layout='constrained')
        for ax,s in zip(axes[0],methods):
            categories=['Opportunities','Comparable text' if s=='D1' else 'Policy checks','Notes','Changed actions','Better than draft','Then succeeded']
            keys=['opportunities','comparable' if s=='D1' else 'checked','notes','changed_actions','improved_actions','improved_then_success']
            if summaries[s]['funnel'][keys[1]] is None:
                del categories[1];del keys[1]
            vals=[summaries[s]['funnel'][k] for k in keys]
            ax.barh(categories[::-1],vals[::-1],color='#4b6888')
            for i,v in enumerate(vals[::-1]):
                ax.text(v+.3,i,str(v),va='center',fontsize=10)
            ax.set_xlim(0,max(vals+[1])*1.18); ax.set_title(s);ax.set_xlabel('Turns')
        fig.suptitle(title+' · feedback stages')
        save(fig,out,'feedback_stages')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--title',required=True)
    a=p.parse_args();figures(a.root,a.out,a.title)
