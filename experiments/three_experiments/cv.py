from common import *
from collections import defaultdict
import random
sets=datasets();data,byrow,_,_=sets[0]
inventories=defaultdict(list)
for row,(nodes,_) in data.items():inventories[tuple(sorted(s for s,c in nodes))].append(row)
groups=sorted(inventories.values(),key=min);random.Random(966).shuffle(groups)
folds=[[] for _ in range(4)]
for g in sorted(groups,key=len,reverse=True):min(folds,key=len).extend(g)
caps=[0,1,2,4,8,16,32];scores=[]
def structure(defs,i):
    rec,a,b,edges=defs[i]
    child=lambda x:structure(defs,x[1]) if x[0]=='h' else x
    return rec,child(a),child(b),edges
evidence=defaultdict(list)
for fold in folds:
    training={r:d for r,d in data.items() if r not in fold}
    ds,_,_=h.train(training,byrow,'nested')
    states=h.initial({r:data[r] for r in fold},byrow)
    # Aggregate held-out program gains; amortize each library over 80 designs.
    curve=[0];gain=0;lib=0
    for i,(rec,a,b,edges) in enumerate(ds):
        gross=0
        for st in states.values():
            opts=st.proposals(ds).get((0,a,b,edges),[])
            hits=[m for m in h.matches(opts,rec) if h.marginal(st,*m,rec)>0]
            before=st.roots
            gross+=sum(h.marginal(st,*m,rec) for m in hits)
            h.apply_hits(st,hits,i)
            gross-=h.w.bits(st.roots)-h.w.bits(before)
        lib+=h.length(h.production,ds[i]);gain+=gross
        evidence[structure(ds,i)].append(gross*80/len(fold)-h.length(h.production,ds[i]))
        curve.append(gain-len(fold)-(lib+h.w.bits(i+1))*len(fold)/80)
    scores.append([curve[min(c,len(ds))] for c in caps])
best=max(range(len(caps)),key=lambda j:sum(v[j] for v in scores));limit=caps[best]
ds,_,_=h.train(data,byrow,'nested')
allowed={k for k,v in evidence.items() if sum(v)>0}
# Refit with an out-of-fold function screen, in addition to the budget control.
import inspect
code=inspect.getsource(h.train).replace('def train(', 'def screened(').replace('if len(across)<2:continue','if len(across)<2 or structure(defs+[key],step) not in allowed:continue')
scope=dict(h.__dict__,structure=structure,allowed=allowed);exec(code,scope)
filtered,_,_=scope['screened'](data,byrow,'nested')
res={}
for label,defs in [('train_only',ds),('cv_budget',ds[:limit]),('cv_function',filtered)]:
    res[label]=[check(i,d,h.transfer(*d[:2],defs),defs) for i,d in enumerate(sets)]
    print(label,len(defs),[v['delta'] for v in res[label]],flush=True)
dump('cv.json',dict(folds=folds,inventory_groups=len(groups),caps=caps,fold_scores=scores,selected_budget=limit,screen_candidates=len(allowed),results=res))
dump('cv_defs.json',dict(cv_budget=ds[:limit],cv_function=filtered))
