"""Report full-codec scores and graph-level paired uncertainty on the original held-out designs."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from freeze import design
from language import HERE

LABELS = {'qwen27':'Qwen3.6-27B','gemma27':'Gemma 3 27B IT','program_search':'Program search'}


def read(name):
    with open(os.path.join(HERE,name+'.json')) as f:
        return json.load(f)


def pooled(scores, cohorts, family):
    net = sum(scores[c][family]['net'] for c in cohorts)
    bits = sum(scores[c]['baseline_bits'] for c in cohorts)
    calls = sum(sum(scores[c][family]['calls'].values()) for c in cohorts)
    return 100*net/bits,net,calls


def main():
    metrics={m:read(m+'_scores') for m in LABELS}
    libraries={m:read(m)['frozen'] for m in LABELS}
    manifest,digest=design()
    for m in LABELS:
        assert read(m)['design_sha256']==digest
        for c,rows in manifest['cohorts'].items():
            assert metrics[m][c]['baseline_sha256']==metrics['program_search'][c]['baseline_sha256']
            assert all(metrics[m][c][f]['verified']==len(rows) for f in ('COPY','RUN','all'))
    cohorts=['historical','fresh']
    assert list(manifest['cohorts'])==cohorts
    out=['# Frozen 27B proposer results','','Positive percentages mean additional net savings over the existing library. Each batch of 80 pays for its library and decoder. All 160 designs were decoded exactly for every method and rule condition.','',
         '| Test set | Proposer | Construction only | Contact runs only | Combined | Construction calls¹ |',
         '|---|---|---:|---:|---:|---:|']
    for subset,groups in [('Pooled (160)',cohorts),('Historical (80)',['historical']),('Fresh (80)',['fresh'])]:
        for m,label in LABELS.items():
            v=[pooled(metrics[m],groups,f) for f in ('COPY','RUN','all')]
            out.append(f'| {subset} | {label} | {v[0][0]:+.2f}% | {v[1][0]:+.2f}% | {v[2][0]:+.2f}% | {v[0][2]:,} |')
    out.extend(['','¹ Calls in the construction-only stream. Each family is encoded and charged separately.','',
                '## Construction-only differences across the original held-out designs','',
                'Paired, stratified bootstrap of graph-body savings with 10,000 draws (seed 969). Results are extra bits saved per design relative to program search. The two observed library-cost differences are held fixed. Intervals reflect sampling of designs within batches, conditional on the frozen lists.',''])
    rng=np.random.default_rng(969)
    # (2, 10000, 80) int64 - bootstrap design indices within each fixed test cohort.
    indices=rng.integers(0,80,(len(cohorts),10000,80))
    for m in ('qwen27','gemma27'):
        bootstrap=np.zeros(10000)
        for j,c in enumerate(cohorts):
            x,y=(metrics[k][c]['COPY'] for k in (m,'program_search'))
            delta=np.array([x['by_row'][str(r)]-y['by_row'][str(r)] for r in manifest['cohorts'][c]])
            bootstrap+=delta[indices[j]].sum(axis=1)-(x['supplement_bits']-y['supplement_bits'])
        low,high=np.percentile(bootstrap/160,[2.5,97.5])
        point=(pooled(metrics[m],cohorts,'COPY')[1]-pooled(metrics['program_search'],cohorts,'COPY')[1])/160
        out.append(f'- {LABELS[m]} minus program search: {point:+.1f} bits/design (95% interval {low:+.1f} to {high:+.1f}).')
    out+=['','![Nominated rules and net savings](comparison.png)','']
    with open(os.path.join(HERE,'results.md'),'w') as f:
        f.write('\n'.join(out))
    rules=sorted(set().union(*libraries.values()))
    fig,(left,right)=plt.subplots(1,2,figsize=(11,max(5.4,len(rules)*.28)),layout='constrained',gridspec_kw={'width_ratios':[1,1.4]})
    # (rules, proposers) bool - membership in each frozen final library.
    flags=np.array([[r in lib for lib in libraries.values()] for r in rules])
    left.imshow(flags,aspect='auto',cmap=matplotlib.colors.ListedColormap(['#f2f4f6','#206068']),vmin=0,vmax=1)
    left.set(xticks=range(3),xticklabels=['Qwen','Gemma','Search'],yticks=range(len(rules)),yticklabels=rules,title='Frozen nominations')
    x=np.arange(3)
    for i,(m,label) in enumerate(LABELS.items()):
        values=[pooled(metrics[m],cohorts,f)[0] for f in ('COPY','RUN','all')]
        bars=right.bar(x+(i-1)*.27,values,.255,label=label,color=['#177d73','#5474a5','#b36032'][i])
        right.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
    right.axhline(0,color='#424752',linewidth=.8)
    right.margins(y=.16)
    right.set(xticks=x,xticklabels=['Constructions','Contact runs','Both'],ylabel='Net savings over existing codec (%)',title='160 held-out designs')
    right.legend(loc='upper center',bbox_to_anchor=(.5,-.07),ncol=2,frameon=False)
    for fmt in ('png','pdf'):
        fig.savefig(os.path.join(HERE,'comparison.'+fmt),dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
