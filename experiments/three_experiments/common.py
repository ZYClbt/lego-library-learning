import sys,json,pickle
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'dsl_hierarchy'))
import run as h
def datasets():
    sets=[]
    for i in (0,1):
        with open(f'.cache/lego/hierarchy_{i}.pkl','rb') as f:sets.append(pickle.load(f))
    return sets
prior=json.loads((root.parent/'dsl_bits/metrics.json').read_text())
def dump(name,obj):
    (root/name).write_text(json.dumps(obj,indent=2,default=lambda x:x.hex() if isinstance(x,bytes) else int(x)))
def check(split,dataset,states,defs):
    return h.evaluate(dataset,states,defs,prior[f'{split}_all'])
