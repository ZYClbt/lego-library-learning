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
patterns = json.loads((folder/'spatial_candidates.json').read_text())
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

results={}
for split,(graphs,ids) in enumerate(zip(datasets('large'),rows)):
    groups,programs=load_records(graphs,ids,stems)
    if split==0:base=propose(groups)
    opts=offers(base,groups);records=[]
    for r,rule in enumerate(base):
        if split and r not in permits:continue
        for gain,call,o in opts[rule.name]:
            records.append((gain,call,o.row,r,0,o))
            for mask,alt in variants(rule,o,call).items():records.append((o.gross-chars(alt),alt,o.row,r,mask,o))
    records.sort(key=lambda x:(-x[0],x[1],x[2]))
    if split==0:
        orig,_=prune_after_packing(base,opts);seed={v.name for v in orig}
        n=len(base);rid={x:i for i,x in enumerate(ids)}
        lines=[f'{n} {len(patterns)} {len(ids)} {len(records)} {len((decoder+table([])).encode())}']
        lines.extend(f'{len(v.body.encode())} {int(v.name in seed)}' for v in base)
        lines.extend(f'{len(e.encode())} 0' for e in entries)
        for g,c,row,r,m,o in records:
            assert max(o.nodes)<100000 and len(o.nodes)<=4
            lines.append(' '.join(map(str,(r,m,g,rid[row],len(o.nodes),*o.nodes))))
        proc=subprocess.run([os.environ.get('LEGO_SELECTOR',str(folder/'select'))],input='\n'.join(lines),capture_output=True,text=True,check=True)
        policies=[]
        for line in proc.stdout.splitlines():
            sc,*ids2=map(int,line.split());policies.append((sc,{i for i in ids2 if i<n},{i-n for i in ids2 if i>=n}))
        permits=set.union(*(x[1] for x in policies))
        assert policies[1][0]>=policies[0][0]
    for label,(score,rs,hs) in zip(('plain','shared'),policies):
        metrics=evaluate(rs,hs,records,graphs,ids,programs)
        if not split:assert metrics['net']==score
        results[f'{split}_{label}']=metrics
        print(split,label,{k:v for k,v in metrics.items() if k not in ('examples','counts')},flush=True)
        if label=='shared' and not split:
            (folder/'construction_library.lego').write_text(''.join(base[i].body for i in sorted(rs)))
            (folder/'frozen_spatial.py').write_text(decoder+table(hs))
(folder/'metrics.json').write_text(json.dumps(results,indent=2))
