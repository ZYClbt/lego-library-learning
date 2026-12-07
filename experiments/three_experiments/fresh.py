from common import *
import numpy as np
from component_subset import arrays,get_graph
source=baseline_file=root.parent/'dsl_bits'/'run.py'
ctx={'__file__':str(source),'__name__':'frozen_encoder'}
exec(compile(source.read_text().split('experiment={}')[0],str(source),'exec'),ctx)
archive=arrays('sft');sizes=np.diff(archive['node_ptr']);edges=np.diff(archive['edge_ptr'])
studs=np.diff(np.r_[0,np.cumsum(archive['edge_kind']<=1)][archive['edge_ptr']])
eligible=np.flatnonzero((sizes>=60)&(sizes<=120)&(edges>0)&(5*studs>=4*edges))
original,old=datasets()
excluded=set(original[0])|set(old[0])
inventories={tuple(sorted(s for s,c in nodes)) for dataset in (original,old) for nodes,es in dataset[0].values()}
ids=[];graphs=[]
for row in np.random.default_rng(20261207).permutation(eligible).tolist():
    if row in excluded:continue
    graph=get_graph(archive,row);key=tuple(sorted(graph['part_ids'].tolist()))
    if key in inventories:continue
    ids.append(row);graphs.append(graph);inventories.add(key)
    if len(ids)==80:break
assert len(ids)==80
# Recreate exactly the training representation, then apply only the frozen rules.
train_graphs=ctx['datasets']('large')[0];groups,_=ctx['load_records'](train_graphs,ctx['rows'][0],ctx['stems'])
base=ctx['propose'](groups);ctx['base']=base;ctx['defs']=[ctx['fields'](r) for r in base]
f=json.loads((source.parent/'frozen.json').read_text());ctx['pool']=list(map(ctx['nested'],f['patterns']));ctx['target_id']=f['target_id']
rs=set(f['policies']['all']['rules']);hs=set(f['policies']['all']['helpers'])
data={r:ctx['graph_fields'](g) for r,g in zip(ids,graphs)}
groups,_=ctx['load_records'](graphs,ids,ctx['stems']);opts=ctx['matching'](groups)
rr=ctx['records']([v if i in rs else [] for i,v in enumerate(opts)],data)
batch=ctx['pack'](rr,rs,hs);byrow={}
for item in batch:byrow.setdefault(item[3].row,[]).append(item)
m=ctx['measure'](data,rr,rs,hs)
Path('.cache/lego').mkdir(parents=True, exist_ok=True)
with open('.cache/lego/fresh.pkl','wb') as fp:pickle.dump((data,byrow,original[2],original[3]),fp)
dump('fresh_flat.json',dict(rows=ids,metrics=m,seed=20261207))
print(m,flush=True)
