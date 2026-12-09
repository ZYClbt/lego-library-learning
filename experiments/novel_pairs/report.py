"""Create the transfer summary, exact examples and presentation figure from verified metrics."""
import csv
import json
import os
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

HERE=os.path.dirname(os.path.abspath(__file__))

def read(name):
    with open(os.path.join(HERE,name)) as f:
        return json.load(f)

def interval(successes,total):
    ci=binomtest(successes,total).proportion_ci(method='wilson')
    return [ci.low,ci.high]

def main():
    data=read('metrics.json')
    summary=[]
    for arm,metric in data.items():
        for kind in ('novel','familiar'):
            ts=[t for t in metric['targets'] if t['kind']==kind]
            if not ts:
                continue
            full=sum(t['full_coverage'] for t in ts)
            summary.append(dict(cohort=arm,target=kind,n=len(ts),hits=sum(bool(t['covered']) for t in ts),
                                full=full,core_hits=sum(t['core_hit'] for t in ts),unique_pairs=len({tuple(t['types']) for t in ts}),
                                hit_rate=full/len(ts),interval=interval(full,len(ts)),
                                removal_bits=sum(t['target_removal_bits'] for t in ts)))
    by_row={}
    for t in data['within']['targets']:
        by_row.setdefault(t['row'],{})[t['kind']]=int(t['full_coverage'])
    # (80,) int8 - paired novel minus familiar coverage indicator per design.
    differences=np.array([v['novel']-v['familiar'] for v in by_row.values()],dtype=np.int8)
    rng=np.random.default_rng(20261209)
    # (20000,) float64 - bootstrap paired rate differences over whole sampled designs.
    draws=rng.choice(differences,(20000,len(differences)),replace=True).mean(axis=1)
    paired=dict(difference=float(differences.mean()),interval=list(np.quantile(draws,[.025,.975])),
                discordant_novel=int(sum(differences>0)),discordant_familiar=int(sum(differences<0)))
    summary_path=os.path.join(HERE,'summary.json')
    with open(summary_path,'w') as f:
        json.dump(dict(coverage=summary,paired=paired),f,indent=2)
        f.write('\n')
    fig,axes=plt.subplots(1,2,figsize=(12,5.25),gridspec_kw={'width_ratios':[1.1,1]})
    fig.subplots_adjust(left=.09,right=.98,bottom=.20,top=.76,wspace=.40)
    fig.suptitle('Do frozen construction rules cover an unseen brick pairing?',x=.045,y=.98,ha='left',
                 fontsize=20,fontweight='bold')
    fig.text(.045,.865,'Both part types appeared in training. A new pair never touched in any of the 80 training designs.',fontsize=12)
    ax=axes[0]
    colors={'novel':'#00776e','familiar':'#ad6023'}
    width=.30
    for offset,kind in [(-.17,'novel'),(.17,'familiar')]:
        for x,arm in enumerate([kind,'within']):
            m=next(r for r in summary if r['cohort']==arm and r['target']==kind)
            pos=x+offset
            y=100*m['hit_rate']
            lo,hi=(100*v for v in m['interval'])
            ax.bar(pos,y,width,color=colors[kind],label=kind.capitalize()+' pair' if x==0 else None)
            ax.errorbar(pos,y,yerr=[[y-lo],[hi-y]],fmt='none',ecolor='#27313b',capsize=4,lw=1)
            ax.text(pos,hi+2,f"{m['full']}/{m['n']}",ha='center',fontsize=10)
    ax.set(xlim=(-.55,1.55),ylim=(0,80),ylabel='Target interfaces fully covered (%)',
           xticks=[0,1],xticklabels=['Separate designs\n14 per arm','Same design\n80 paired targets'])
    ax.set_title('A   Calls on the designated interface',loc='left',fontsize=13,fontweight='bold')
    ax.legend(frameon=False,loc='upper left',fontsize=10,ncol=2)
    ax=axes[1]
    vals=[100*(1-data[k]['complete']/data[k]['ordinary']) for k in ('novel','familiar','within')]
    ax.barh(range(3),vals,color=['#00776e','#ad6023','#46678e'],height=.48)
    ax.axvline(0,color='#27313b',lw=.9)
    for j,v in enumerate(vals):
        ax.text(v+(.27 if v>=0 else -.23),j,f'{v:+.2f}%',ha='left' if v>=0 else 'right',va='center',fontsize=11)
    ax.set(yticks=range(3),yticklabels=['Novel (14)','Familiar (14)','Same-design (80)'],xlim=(-5.6,15.3),
           xlabel='Net savings vs. ordinary encoding (%)')
    ax.invert_yaxis()
    ax.set_title('B   Whole-design storage',loc='left',fontsize=13,fontweight='bold')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=10)
    fig.text(.045,.045,'A: 95% Wilson intervals.   B: each stream pays its full library and decoder costs; the 80 paired targets share one stream.',fontsize=10)
    for ext in ('png','pdf'):
        fig.savefig(os.path.join(HERE,'transfer.'+ext),dpi=190)
    plt.close(fig)

if __name__=='__main__':
    main()
