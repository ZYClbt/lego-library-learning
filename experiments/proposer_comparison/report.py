"""Render the proposal lists and their held-out storage scores for presentation."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

HERE=os.path.dirname(os.path.abspath(__file__))

def read(path):
    with open(path) as f:
        return json.load(f)

def main():
    names=('constrained','program_search')
    libraries=[read(os.path.join(HERE,n+'.json'))['frozen'] for n in names]
    rules=sorted(set().union(*libraries))
    metrics=read(os.path.join(HERE,'constrained_metrics.json'))
    matched=read(os.path.join(HERE,'../compression_controls/matched.json'))
    fig,(selected,performance)=plt.subplots(1,2,figsize=(13,7.3),gridspec_kw={'width_ratios':[.86,1.6]})
    fig.subplots_adjust(left=.22,right=.97,top=.81,bottom=.16,wspace=.46)
    fig.suptitle('Which rules did Gemma and program search select?',x=.035,y=.975,ha='left',fontsize=22,fontweight='bold')
    fig.text(.035,.885,'Identical three training designs and 72-rule language. Gemma used grammar-constrained decoding. Each proposer could nominate ten rules.',fontsize=12)
    # (R, 2) uint8 - rule nominated by the language model or the symbolic search.
    flags=np.array([[r in lib for lib in libraries] for r in rules],dtype=np.uint8)
    selected.imshow(flags,cmap=ListedColormap(['#eef1f2','#255467']),vmin=0,vmax=1,aspect='auto',interpolation='nearest')
    shapes={'pair':'Brick pair','chain2':'Three-brick chain','chain3':'Four-brick chain',
            'fork':'Two branches out','merge':'Two branches in','fork_chain':'Branch plus chain'}
    def friendly(rule):
        family,*params=rule.split('/')
        if family=='COPY':
            return f'{shapes[params[0]]} · ≥{params[1]} / link'
        return f'Port steps ({int(params[0]):+d}, {int(params[1]):+d}) · ≥{params[2]}'
    selected.set(xticks=[0,1],xticklabels=['Gemma','Search'],yticks=range(len(rules)),yticklabels=[friendly(r) for r in rules])
    selected.xaxis.tick_top()
    selected.tick_params(length=0,pad=5,labelsize=10)
    for i,r in enumerate(rules):
        for j,name in enumerate(names):
            if flags[i,j]:
                number=sum(metrics[s][name]['all']['calls'][r] for s in ('historical','fresh'))
                selected.text(j,i,str(number),ha='center',va='center',color='white',fontsize=10,weight='bold')
    positions=np.array([0,1,2,3.5,4.5,5.5])
    cases=[(s,f) for s in ('historical','fresh') for f in ('all','COPY','RUN')]
    values={}
    for j,name in enumerate(names):
        values[name]=[100*metrics[s][name][f]['net']/matched[s]['learned']['total_bits'] for s,f in cases]
        bars=performance.barh(positions+(j-.5)*.34,values[name],height=.29,color=('#257a70','#a2592e')[j],
                              label=('Gemma 3 12B','Program search')[j])
        performance.bar_label(bars,fmt='%.2f',fontsize=9,padding=3)
    all_values=sum(values.values(),[])
    performance.set_xlim(min(0,min(all_values))-1.6,max(0,max(all_values))+1.4)
    performance.set(yticks=positions,yticklabels=['Historical · all','Copies','Port runs','Fresh · all','Copies','Port runs'],
                    xlabel='Net savings over the existing library (%)')
    performance.axvline(0,color='#36444b',lw=.8)
    performance.axhline(2.74,color='#c3cbd0',lw=.9)
    performance.invert_yaxis()
    performance.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1.005),ncol=2,fontsize=10)
    for axis in (selected,performance):
        axis.spines[['top','right','bottom','left']].set_visible(False)
    fig.text(.035,.048,'Left: selected rules; numbers count actual calls across 160 holdout designs. Blank = unselected.  Right: each family pays its own decoder cost.',fontsize=10)
    for extension in ('pdf','png'):
        fig.savefig(os.path.join(HERE,'comparison.'+extension),dpi=180)
    plt.close(fig)

if __name__=='__main__':
    main()
