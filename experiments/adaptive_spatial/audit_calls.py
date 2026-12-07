"""Check every use of a new helper against the original ten on the same part."""
from pathlib import Path
source=Path(__file__).with_name('adaptive.py')
exec(compile(source.read_text().split('train,test=datasets')[0],str(source),'exec'))
frozen=json.loads((folder/'frozen.json').read_text())
prior=list(map(nested,json.loads((folder.parent/'shared_spatial/spatial_candidates.json').read_text())))
learned={int(i):nested(p) for i,p in frozen['patterns'].items()}
@lru_cache(None)
def predictions(stem,end,ids,library):
    matches=[]
    for i,p in library:
        if len(p[2])!=len(ids):continue
        try: actual=spatial.ports(stem,end,p)
        except ValueError:continue
        if actual==ids:matches.append(i)
    return tuple(matches)
def match(stem,end,ids):
    return predictions(stem,end,ids,tuple(learned.items()))
train,test=datasets('large')
groups,_=load_records(train,rows[0],stems);base=propose(groups)
rs={i for i,r in enumerate(base) if r.name in frozen['rules']}
groups,_=load_records(test,rows[1],stems)
packed=pack(make_records(offers([base[i] for i in sorted(rs)],groups),rs),rs,learned)
counts=Counter();novel=Counter();examples=defaultdict(dict)
for _,call,row,r,m,o in packed:
    if not m:continue
    for role,i in arguments(call)[1][1].items():
        counts[i]+=1
        if learned[i] in prior:continue
        end=role%2;node=role//2
        cols=[2*len(o.nodes)+3*j+end for j,edge in enumerate(base[r].topology[1]) if edge[end]==node]
        ids=tuple(int(o.values[c]) for c in cols);stem=ast.literal_eval(o.values[node])
        if predictions(stem,end,ids,tuple(enumerate(prior))):continue
        novel[i]+=1
        examples[i].setdefault(base[r].name,dict(model=row,stem=stem,role=role,nodes=o.nodes,ports=ids,edges=base[r].topology[1],call=call))
assert counts==Counter({int(i):v for i,v in json.loads((folder/'metrics.json').read_text())['heldout']['counts'].items()})
print(dict(novel),flush=True)
(folder/'novel_calls.json').write_text(json.dumps(dict(counts=counts,unmatched_by_old=novel,examples=examples),indent=2))
