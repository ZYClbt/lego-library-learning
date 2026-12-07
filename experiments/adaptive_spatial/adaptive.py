"""Joint rule and spatial-function dictionary selection on the large BrickNet cohort."""
import ast
import itertools
import json
import os
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import spatial
from bricknet_dsl import interpret
from induce_graph_rules import load_records, propose, offers, prune_after_packing
from learn_components import chars, expand, arguments
from method_matrix import datasets

folder = Path(__file__).resolve().parent
patterns = []
def nested(x):
    return tuple(map(nested,x)) if isinstance(x,list) else x
patterns = list(map(nested,patterns))
stems = list(json.loads(Path('data/bricknet/part_names.json').read_text()))
vocab = {s:i for i,s in enumerate(stems)}
rows = [json.loads(Path('results/cohort_gallery/cohorts.json').read_text())['large']['rows'],
        json.loads(Path('results/induced_graph_rules/summary.json').read_text())['heldout_rows']]
decoder = (folder/'spatial.py').read_text()+'\ntree = ast.parse(library_source)\n'
entries = [f"    {i}: lambda stem,end: ports(stem,end,{p!r}),\n" for i,p in enumerate(patterns)]
def table(ids):
    return 'functions = {\n'+''.join(entries[i] for i in sorted(ids))+'}\n'
@lru_cache(None)
def match(stem,end,ids):
    result=[]
    for i,p in enumerate(patterns):
        if len(p[2])!=len(ids):continue
        try: found=spatial.ports(stem,end,p)
        except ValueError:continue
        if found==ids:result.append(i)
    return result

def variants(r,o,original):
    groups=defaultdict(list)
    for j,(a,b) in enumerate(r.topology[1]):
        for end,node in enumerate((a,b)):
            col=2*len(o.nodes)+3*j+end
            groups[2*node+end].append(col)
    blocks=[]
    for k,cols in groups.items():
        omitted={r.exprs[c] for c in cols if isinstance(r.exprs[c],int)}
        if len(omitted)<2:continue
        hits=match(ast.literal_eval(o.values[k//2]),k%2,tuple(int(o.values[c]) for c in cols))
        if hits:blocks.append([(k,i,omitted) for i in hits])
    best={}
    for choice in itertools.product(*[[None]+x for x in blocks]):
        chosen={k:i for item in choice if item for k,i,_ in [item]}
        if not chosen:continue
        omitted=set.union(*(item[2] for item in choice if item))
        args=[str(int(r.name[1:])),repr(dict(sorted(chosen.items()))),*[repr('p'+str(n)) for n in o.nodes],*[o.values[col] for col in r.cols if col not in omitted]]
        call=f"S({', '.join(args)}, slots={o.slots!r})"
        if len(call)>=len(original):continue
        mask=sum(1<<i for i in set(chosen.values()))
        if mask not in best or (len(call),call)<(len(best[mask]),best[mask]):best[mask]=call
    return best

def pack(records,rs,hs):
    mask=sum(1<<i for i in hs); used=defaultdict(set);chosen=[]
    for g,call,row,r,m,o in records:
        if r in rs and not m&~mask and used[row].isdisjoint(o.nodes):
            chosen.append((g,call,row,r,m,o));used[row].update(o.nodes)
    return chosen

def evaluate(rs,hs,records,graphs,ids,programs):
    lib=''.join(base[r].body for r in sorted(rs))
    dictionary=(decoder+table(hs)) if hs else ''
    env={'library_source':lib}
    if hs:exec(dictionary,env)
    defs={f.name:f for f in ast.parse(lib).body}
    batch=pack(records,rs,hs); restored=defaultdict(list);examples=defaultdict(dict);counts=Counter()
    for _,call,row,r,m,o in batch:
        if m:
            _,a,kw=arguments(call)
            name,vs=env['S'](*a)
            for k,i in a[1].items():
                group=env['layout'](name)[1][k];params=env['layout'](name)[0];bind=dict(zip(params,vs))
                value=lambda x:bind[x.id] if isinstance(x,ast.Name) else x.value
                counts[i]+=1
                examples[i].setdefault(name,dict(row=row,nodes=o.nodes,stem=value(group[0][0]),ports=[value(port) for _,port in group],role=k,call=call))
            call=f"{name}({', '.join(map(repr,vs))}, slots={kw['slots']!r})"
            assert call==base[r].offer(o)[1]
        restored[row].append(call)
    for row,graph in zip(ids,graphs,strict=True):
        cs=restored[row]; used={s for c in cs for s in arguments(c)[2]['slots']}
        result=interpret(expand(cs+[l for i,l in enumerate(programs[row]) if i not in used],defs),vocab)
        assert all((v.dtype,v.shape,v.tobytes())==(result[k].dtype,result[k].shape,result[k].tobytes()) for k,v in graph.items())
    gross=sum(h[0] for h in batch);cost=len((lib+dictionary).encode())
    return dict(net=gross-cost,gross=gross,cost=cost,raw=sum(chars(l) for ls in programs.values() for l in ls),rules=len(rs),helpers=len(hs),verified=len(graphs),helper_calls=sum(counts.values()),examples=examples,counts=counts)

import numpy as np
from collections import namedtuple

def rounded(v):
    return tuple(int(round(x)) if abs(x-round(x))<1e-7 else round(float(x),7) for x in v)

@lru_cache(None)
def geometry(stem,end,ids):
    grid=spatial.grid(stem,end)
    if not all(i in grid for i in ids):return None
    # (P, 3) float64: catalog connector centers in local coordinates
    xyz=np.array(list(grid.values())); pts=np.array([grid[i] for i in ids])
    half=np.ptp(xyz,axis=0)/2; center=pts.mean(axis=0)
    return tuple(rounded(p-center) for p in pts),rounded(half),rounded(center-xyz.min(axis=0)-half)

def definition(i,p):
    return f"    {i}: lambda stem,end: ports(stem,end,{p!r}),\n"

def propose_geometry(batch,limit):
    observations=defaultdict(lambda:defaultdict(list))
    for idx,(_,call,row,r,mask,o) in enumerate(batch):
        used=arguments(call)[1][1] if mask else {}
        rule=base[r];groups=defaultdict(list)
        for j,edge in enumerate(rule.topology[1]):
            for end,node in enumerate(edge):groups[2*node+end].append(2*len(o.nodes)+3*j+end)
        for k,cols in groups.items():
            if k in used:continue
            variables={rule.exprs[c] for c in cols if isinstance(rule.exprs[c],int)}
            if len(variables)<2:continue
            stem=ast.literal_eval(o.values[k//2]);end=k%2;ids=tuple(int(o.values[c]) for c in cols)
            desc=geometry(stem,end,ids)
            if desc is None:continue
            shape,h,y=desc
            gain=sum(len(o.values[c])+2 for c in variables)-(6 if used else len(str(r))+7)
            if gain>0:observations[shape][h,y].append((idx,k,gain,row,stem,end,ids))
    proposals={}
    for shape,obs in observations.items():
        fits={((0,0,0),y) for h,y in obs}
        for (h,y),(h2,y2) in itertools.combinations(obs,2):
            dx=np.subtract(h,h2);dy=np.subtract(y,y2)
            if np.any((dx==0)&(abs(dy)>1e-6)):continue
            slope=np.divide(dy,dx,out=np.zeros(3),where=dx!=0)
            fits.add((rounded(slope),rounded(y-slope*h)))
        for slope,bias in fits:
            key=(slope,bias,shape)
            if key in patterns:continue
            support=set();hits={}
            for (h,y),items in obs.items():
                if any(abs(a*b+c-z)>1e-5 for a,b,c,z in zip(slope,h,bias,y)):continue
                for i,k,g,row,stem,end,ids in items:
                    try:pred=spatial.ports(stem,end,key)
                    except ValueError:continue
                    if pred==ids:hits[i,k]=g;support.add(row)
            if len(support)>=2:proposals[key]=hits
    # Greedily shortlist candidates by additional training port blocks covered.
    covered=set();added=[]
    while proposals and len(added)<limit:
        def priority(key):
            gain=sum(g for hit,g in proposals[key].items() if hit not in covered)
            return (gain-len(definition(len(patterns)+len(added),key)),key)
        key=max(proposals,key=priority)
        if priority(key)[0]<=0:break
        covered.update(proposals.pop(key));added.append(key)
    return added

def make_records(opts,allowed=None):
    records=[]
    for r,rule in enumerate(base):
        if allowed is not None and r not in allowed:continue
        for gain,call,o in opts[rule.name]:
            records.append((gain,call,o.row,r,0,o))
            for m,c in variants(rule,o,call).items():records.append((o.gross-chars(c),c,o.row,r,m,o))
    return sorted(records,key=lambda x:(-x[0],x[1],x[2]))

def choose(records,rs,ids):
    n=len(base);rid={x:i for i,x in enumerate(ids)}
    lines=[f'{n} {len(patterns)} {len(ids)} {len(records)} {len((decoder+table([])).encode())}']
    lines.extend(f'{len(v.body.encode())} {int(i in rs)}' for i,v in enumerate(base))
    lines.extend(f'{len(e.encode())} 0' for e in entries)
    for g,c,row,r,m,o in records:
        assert max(o.nodes)<100000 and len(o.nodes)<=4 and m<2**30
        lines.append(' '.join(map(str,(r,m,g,rid[row],len(o.nodes),*o.nodes))))
    lines=subprocess.run([os.environ['LEGO_SELECTOR']],input='\n'.join(lines),text=True,capture_output=True,check=True).stdout.splitlines()
    score,*indices=map(int,lines[-1].split())
    return score,{i for i in indices if i<n},{i-n for i in indices if i>=n}

train,test=datasets('large')
groups,programs=load_records(train,rows[0],stems)
base=propose(groups);opts=offers(base,groups)
orig,_=prune_after_packing(base,opts)
rs={i for i,r in enumerate(base) if r.name in {x.name for x in orig}}
records=make_records(opts)
score,rs,hs=choose(records,rs,rows[0])
history=[]
for step in range(3):
    batch=pack(records,rs,hs)
    added=propose_geometry(batch,9)
    print('round',step,'added',len(added),flush=True)
    if not added:break
    patterns.extend(added);entries[:]=[definition(i,p) for i,p in enumerate(patterns)]
    match.cache_clear()
    records=make_records(opts)
    candidate,newrs,newhs=choose(records,rs,rows[0])
    history.append(dict(round=step+1,proposed=len(added),net=candidate,rules=len(newrs),helpers=len(newhs)))
    print(history[-1],flush=True)
    if candidate<=score:break
    score,rs,hs=candidate,newrs,newhs

train_metrics=evaluate(rs,hs,records,train,rows[0],programs)
assert train_metrics['net']==score
library=''.join(base[i].body for i in sorted(rs))
(folder/'construction_library.lego').write_text(library)
(folder/'frozen_spatial.py').write_text(decoder+table(hs))
(folder/'frozen.json').write_text(json.dumps(dict(patterns={i:patterns[i] for i in sorted(hs)},rules=[base[i].name for i in sorted(rs)],history=history),indent=2))
# Keep IDs stable and restrict test-time candidate matching to frozen definitions.
original_match=match
def match(stem,end,ids):
    return [i for i in original_match(stem,end,ids) if i in hs]
groups,programs=load_records(test,rows[1],stems)
records=make_records(offers([base[i] for i in sorted(rs)],groups),rs)
test_metrics=evaluate(rs,hs,records,test,rows[1],programs)
(folder/'metrics.json').write_text(json.dumps(dict(train=train_metrics,heldout=test_metrics),indent=2))
for m in [train_metrics,test_metrics]:print({k:v for k,v in m.items() if k not in ('examples','counts')},flush=True)
