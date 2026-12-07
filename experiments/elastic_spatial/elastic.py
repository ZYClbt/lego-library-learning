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

def make_records(opts,allowed=None):
    records=[]
    for r,rule in enumerate(base):
        if allowed is not None and r not in allowed:continue
        for gain,call,o in opts[rule.name]:
            records.append((gain,call,o.row,r,0,o))
            for m,c in variants(rule,o,call).items():records.append((o.gross-chars(c),c,o.row,r,m,o))
    return sorted(records,key=lambda x:(-x[0],x[1],x[2]))

def choose(records,rs,ids,enabled):
    n=len(base);rid={x:i for i,x in enumerate(ids)}
    lines=[f'{n} {len(patterns)} {len(ids)} {len(records)} {len((decoder+table([])).encode())}']
    lines.extend(f'{len(v.body.encode())} {int(i in rs)}' for i,v in enumerate(base))
    lines.extend(f'{len(e.encode())} {int(i in enabled)}' for i,e in enumerate(entries))
    for g,c,row,r,m,o in records:
        assert max(o.nodes)<100000 and len(o.nodes)<=4 and m<2**30
        lines.append(' '.join(map(str,(r,m,g,rid[row],len(o.nodes),*o.nodes))))
    lines=subprocess.run([os.environ['LEGO_SELECTOR']],input='\n'.join(lines),text=True,capture_output=True,check=True).stdout.splitlines()
    score,*indices=map(int,lines[-1].split())
    return score,{i for i in indices if i<n},{i-n for i in indices if i>=n}

def blocks(rule,o):
    groups=defaultdict(list)
    for j,edge in enumerate(rule.topology[1]):
        for end,node in enumerate(edge):
            groups[2*node+end].append((2*len(o.nodes)+3*j+end,edge[1-end]))
    for k,items in groups.items():
        variables={rule.exprs[c] for c,_ in items if isinstance(rule.exprs[c],int)}
        if len(variables)<2:continue
        yield k,ast.literal_eval(o.values[k//2]),tuple(int(o.values[c]) for c,_ in items),tuple(peer for _,peer in items),variables

@lru_cache(None)
def projected(stem,end,ids):
    grid=spatial.grid(stem,end)
    if any(i not in grid for i in ids):return ()
    # (P,3) float64: port coordinates relative to the bounding-box center.
    coords=np.array([grid[i] for i in ids]);xyz=np.array(list(grid.values()))
    half=np.ptp(xyz,axis=0)/2; centered=coords-(xyz.min(0)+half)
    choices=[]
    for axis,w in enumerate(half):
        z=centered[:,axis];zero=np.zeros(len(z),dtype=int)
        modes={tuple(zero)}
        if w:
            modes.update([tuple(zero-1),tuple(zero+1),tuple(np.sign(z).astype(int)),tuple(np.clip(np.rint(z/w),-1,1).astype(int))])
        choices.append(sorted(modes))
    result=[]
    for axes in itertools.product(*choices):
        if not any(len(set(col))>1 for col in axes):continue
        slopes=np.array(axes).T
        key=(tuple(map(rounded,slopes)),(0,0,0),tuple(map(rounded,centered-half*slopes)))
        result.append(key)
    return tuple(result)

def mine(batch):
    hits=defaultdict(list)
    for idx,(_,call,row,r,mask,o) in enumerate(batch):
        for k,stem,ids,_,variables in blocks(base[r],o):
            gain=sum(len(o.values[c])+2 for c in variables)-len(str(r))-7
            if gain<=0:continue
            shape=geometry(stem,k%2,ids)
            if not shape:continue
            for p in projected(stem,k%2,ids):
                hits[p].append((idx,k,gain,row,shape[0]))
    # Only retain layouts observed with different actual inter-port spacing in training.
    valid={p:v for p,v in hits.items() if len({x[3] for x in v})>=2 and len({x[4] for x in v})>=2}
    chosen=[];covered=set()
    while valid and len(chosen)<16:
        def priority(p):
            return sum(g for i,k,g,_,_ in valid[p] if (i,k) not in covered)-len(definition(len(patterns)+len(chosen),p)),p
        p=max(valid,key=priority)
        if priority(p)[0]<=0:break
        covered.update((i,k) for i,k,*_ in valid.pop(p))
        chosen.append(p)
    return chosen

train,test=datasets('large')
groups,programs=load_records(train,rows[0],stems)
base=propose(groups);opts=offers(base,groups)
prior=json.loads((folder.parent/'adaptive_spatial'/'frozen.json').read_text())
# Preserve original IDs even if an intermediate candidate was pruned.
patterns.extend(nested(prior['patterns'].get(str(i),[[],[],[]])) for i in range(max(map(int,prior['patterns']))+1))
seed_h=set(map(int,prior['patterns']))
rs={i for i,v in enumerate(base) if v.name in prior['rules']}
records=make_records(opts);batch=pack(records,rs,seed_h)
start=len(patterns)
added=mine(batch)
# Include local assemblies that lost the first overlap competition.
best_by_nodes={}
for record in records:
    _,_,row,r,mask,o=record
    if not mask:best_by_nodes.setdefault((row,o.nodes),record)
expanded=mine(list(best_by_nodes.values()))
added=list(dict.fromkeys(added+expanded))[:22]
print('elastic shortlist',len(added),flush=True)
entries[:]=[definition(i,p) for i,p in enumerate(patterns)]
plain_score,plain_rs,plain_hs=choose(records,rs,rows[0],seed_h)
patterns.extend(added);entries[:]=[definition(i,p) for i,p in enumerate(patterns)]
match.cache_clear();records=make_records(opts)
choices=[choose(records,plain_rs,rows[0],initial) for initial in (
    plain_hs, plain_hs|set(range(start,len(patterns))),set(range(start,len(patterns))))]
score,rs,hs=max(choices,key=lambda fit:fit[0])
print('matched control and three training starts',plain_score,[x[0] for x in choices],sorted(hs),flush=True)
assert score>=plain_score
train_metrics=evaluate(rs,hs,records,train,rows[0],programs)
(folder/'frozen.json').write_text(json.dumps(dict(patterns={i:patterns[i] for i in sorted(hs)},rules=[base[i].name for i in sorted(rs)],elastic_ids=sorted(i for i in hs if i>=start),shortlist=len(added),train_net=score,matched_train_net=plain_score),indent=2))
(folder/'construction_library.lego').write_text(''.join(base[i].body for i in sorted(rs)))
(folder/'frozen_spatial.py').write_text(decoder+table(hs))
groups,programs=load_records(test,rows[1],stems);opts=offers([base[i] for i in sorted(rs|plain_rs)],groups)
records=make_records(opts,rs|plain_rs)
metrics=evaluate(rs,hs,records,test,rows[1],programs)
(folder/'metrics.json').write_text(json.dumps(dict(train=train_metrics,heldout=metrics,matched=evaluate(plain_rs,plain_hs,records,test,rows[1],programs)),indent=2))
for m in (train_metrics,metrics): print({k:v for k,v in m.items() if k not in ('counts','examples')},flush=True)

def inspect_calls(batch):
    examples=[]
    for _,call,row,r,m,o in batch:
        if not m:continue
        ch=arguments(call)[1][1]
        for k,stem,ids,peers,_ in blocks(base[r],o):
            i=ch.get(k,-1)
            if i<start:continue
            grid=spatial.grid(stem,k%2); coords=np.array([grid[p] for p in ids]);xyz=np.array(list(grid.values()))
            parts=[ast.literal_eval(o.values[n]) for n in range(len(o.nodes))]
            unique=sorted(set(peers)); same=len(unique)==2 and parts[unique[0]]==parts[unique[1]]
            for axis in [0,2]:
                if len(set(s[axis] for s in patterns[i][0]))<2:continue
                val=coords[:,axis];lo,hi=xyz[:,axis].min(),xyz[:,axis].max()
                ends=bool(len(unique)==2 and any(max(val[j] for j,p in enumerate(peers) if p==a)<min(val[j] for j,p in enumerate(peers) if p==b) for a,b in (unique,unique[::-1])) and val.min()==lo and val.max()==hi)
                examples.append(dict(helper=i,rule=base[r].name,model=row,nodes=o.nodes,owner=k//2,end=k%2,ids=ids,peers=peers,parts=parts,axis=axis,span=float(hi-lo),long_axis=bool(hi-lo>=max(np.ptp(xyz[:,[0,2]],axis=0))),same=same,ends=ends,grid={j:list(map(float,v)) for j,v in grid.items()},call=call,equality=bool(same and base[r].exprs[unique[0]]==base[r].exprs[unique[1]])))
    return examples
examples=inspect_calls(pack(records,rs,hs))
(folder/'instances.json').write_text(json.dumps(examples))
print('paired ends',sum(e['same'] and e['ends'] for e in examples),flush=True)
