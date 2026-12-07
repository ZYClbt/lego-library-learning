"""Freeze the original DSL calls and cache the exact graph records."""
import sys,pickle
from pathlib import Path
here=Path(__file__).resolve().parent
baseline=here.parent/'dsl_bits'
sys.path.insert(0,str(baseline))
source=baseline/'run.py'
exec(compile(source.read_text().split('experiment={}')[0].replace('out=Path(__file__).resolve().parent','out=baseline'),str(source),'exec'))
frozen=json.loads((out/'frozen.json').read_text())
pool=list(map(nested,frozen['patterns']));target_id=frozen['target_id']
rs=set(frozen['policies']['all']['rules']);hs=set(frozen['policies']['all']['helpers'])
Path('.cache/lego').mkdir(parents=True, exist_ok=True)
for split,gs in enumerate(datasets('large')):
    ids=rows[split];data={row:graph_fields(g) for row,g in zip(ids,gs,strict=True)}
    groups,_=load_records(gs,ids,stems)
    if not split:base=propose(groups);defs=[fields(r) for r in base]
    options=matching(groups)
    rr=records([v if i in rs else [] for i,v in enumerate(options)],data)
    batch=pack(rr,rs,hs);byrow=defaultdict(list)
    for h in batch:byrow[h[3].row].append(h)
    with open(f'.cache/lego/hierarchy_{split}.pkl','wb') as f:
        pickle.dump((data,dict(byrow),{r:defs[r] for r in rs},{i:pool[i] for i in hs}),f)
    print(split,len(batch),flush=True)
