"""Post-freeze comparison of connector lists against all ten historical functions."""
import ast
import json
from pathlib import Path
import spatial

root = Path(__file__).resolve().parent
previous = root.parent/'shared_spatial'
old = json.loads((previous/'spatial_candidates.json').read_text())
frozen = json.loads((root/'frozen.json').read_text())['patterns']
metrics = json.loads((root/'metrics.json').read_text())['heldout']
catalog = json.loads(Path('data/bricknet/part_names.json').read_text())
defs = {f.name:f for f in ast.parse((root/'construction_library.lego').read_text()).body}
def nested(x):
    return tuple(map(nested,x)) if isinstance(x,list) else x
out = {}
for key,pattern in frozen.items():
    examples=[]
    for name,e in metrics['examples'].get(key,{}).items():
        stem=e['stem'];end=e['role']%2; prior=[]
        for i,p in enumerate(old):
            if len(p[2])!=len(e['ports']):continue
            try: ids=spatial.ports(stem,end,nested(p))
            except ValueError:continue
            if list(ids)==e['ports']:prior.append(i)
        f=defs[name]
        edges=[(s.value.args[0].id,s.value.args[2].id) for s in f.body if s.value.func.id=='connect']
        grid=spatial.grid(stem,end)
        xyz=[list(map(float,grid[i])) for i in e['ports']]
        examples.append(dict(rule=name,part=catalog[stem],matched_old=prior,coordinates=xyz,edges=edges,**e))
    out[key]=dict(new=pattern not in old,heldout_calls=metrics['counts'].get(key,0),rules=len(examples),examples=examples)
(root/'comparison.json').write_text(json.dumps(out,indent=2))
for k,v in out.items():
    uncovered=[e for e in v['examples'] if not e['matched_old']]
    print(k,v['new'],v['heldout_calls'],v['rules'],len(uncovered))
    if v['new'] and len(uncovered)>1:
        for e in uncovered[:2]:print(e['row'],e['rule'],e['part'],e['ports'],e['edges'],e['coordinates'])
