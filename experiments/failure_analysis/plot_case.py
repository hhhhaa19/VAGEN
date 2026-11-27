"""Plot logged game states as a scientific state-grid figure."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from analyze import Board


def frame(ax,board,state,title):
    grid=board.render_grid(state)
    ax.imshow(grid,cmap=ListedColormap(['#38434d','#f1eee4','#efe1a3','#319777','#c37c35','#4575a8']),vmin=0,vmax=5,interpolation='nearest')
    for r,row in enumerate(grid):
        for c,cell in enumerate(row):
            if cell in (2,3,4,5):
                text={2:'T',3:'B*',4:'B',5:'P'}[cell]
                ax.text(c,r,text,ha='center',va='center',fontsize=14,fontweight='bold',color='#29323b' if cell==2 else 'white')
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    distance=board.distance(state)
    ax.set_title(title+'\n'+('Unsolvable' if distance is None else f'Shortest solution: {distance}'),fontsize=11)


def render(path,out,title,turn=None):
    rec=json.loads(path.read_text());board=Board(rec['initial']['fixed'])
    if turn is None:
        states=[board.state(rec['initial']['state'])]+[board.state(e['after']['state']) for e in rec['events'] if e['executed']]
        captions=['Start']+[f"Turn {e['turn']+1}: "+', '.join(e['executed_actions']) for e in rec['events'] if e['executed']]
    else:
        e=rec['events'][turn];start=board.state(e['before']['state'])
        states=[start,board.play(start,e['draft']['actions']),board.state(e['after']['state'])]
        captions=['Before feedback','Draft: '+', '.join(e['draft']['actions']),'Executed: '+', '.join(e['final']['actions'])]
    fig,axes=plt.subplots(1,len(states),figsize=(2.5*len(states),3.35),layout='constrained')
    for ax,s,caption in zip(axes,states,captions):frame(ax,board,s,caption)
    fig.suptitle(title,fontsize=14)
    fig.supxlabel('P = player    B = box    T = target    B* = box on target',fontsize=10)
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out.with_suffix('.png'),dpi=180,bbox_inches='tight')
    fig.savefig(out.with_suffix('.pdf'),bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--episode',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--title',required=True);p.add_argument('--turn',type=int)
    a=p.parse_args();render(a.episode,a.out,a.title,a.turn)
