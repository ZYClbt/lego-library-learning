from pathlib import Path
import subprocess,re
import ast,json,inspect
from collections import defaultdict,Counter
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from bricknet import load_catalog
from bricknet.graph import _part_info
from induce_graph_rules import load_records,propose,offers,global_pack,prune_after_packing
from method_matrix import datasets
from learn_components import chars,arguments
from bricknet_dsl import interpret


def port_positions(stem,family):
    info=_part_info(load_catalog().id_to_stem.index(stem))
    return {i:tuple(info.frames[i,:3,3]) for i,c in enumerate(info.conns) if c[1]==family}

def locate(stem,family,anchor,offsets):
    grid=port_positions(stem,family)
    pts=np.array(list(grid.values()))
    off=np.array(offsets)
    low=pts.min(0)-off.min(0)
    high=pts.max(0)-off.max(0)
    center=(low+high)/2+(high-low)*anchor/2
    found=[]
    for xyz in center+off:
        hits=[i for i,p in grid.items() if max(abs(p-xyz))<1e-5]
        if len(hits)!=1:raise ValueError("unresolved port")
        found.append(hits[0])
    return tuple(found)

helper='import numpy as np\nfrom bricknet import load_catalog\nfrom bricknet.graph import _part_info\n'+inspect.getsource(port_positions)+'\n'+inspect.getsource(locate)
port_positions=lru_cache(None)(port_positions)
locate=lru_cache(None)(locate)
def rounded(x):return tuple(int(round(v)) if abs(v-round(v))<1e-7 else round(float(v),7) for v in x)
@lru_cache(None)
def describe(stem,fam,ids):
    grid=port_positions(stem,fam)
    if not all(i in grid for i in ids):return
    xyz=np.array([grid[i] for i in ids]);c=xyz.mean(0);off=xyz-c;pts=np.array(list(grid.values()))
    lo=pts.min(0)-off.min(0);hi=pts.max(0)-off.max(0);w=hi-lo
    anchor=rounded(np.divide(2*c-lo-hi,w,out=np.zeros(3),where=w>1e-6))
    offsets=tuple(rounded(v) for v in off)
    try:
        if locate(stem,fam,anchor,offsets)==ids:return anchor,offsets
    except ValueError:pass

def spec(r):
    n,edges=r.topology
    roles=defaultdict(list)
    for j,(a,b) in enumerate(edges):
        roles[a,0].append(2*n+3*j)
        roles[b,1].append(2*n+3*j+1)
    return {k:idx for k,idx in roles.items() if any(isinstance(r.exprs[z],int) for z in idx)}
def sigs(o,specs):
    for (node,end),indices in specs.items():
        ids=tuple(int(o.values[i]) for i in indices)
        pattern=describe(ast.literal_eval(o.values[node]),('stud','hole')[end],ids)
        if pattern is not None:yield (node,end,*pattern)
def wrap(r,k,name):
    node,end,anchor,offsets=k
    indices=spec(r)[node,end]
    predicted={r.exprs[i] for i in indices if isinstance(r.exprs[i],int)}
    cols=tuple(i for i in r.cols if i not in predicted)
    names=[f'n{i}' for i in range(r.topology[0])]+[f'v{i}' for i in cols]
    typ=r.exprs[node]
    typ=f'v{typ}' if isinstance(typ,int) else typ
    lookup=f"locate({typ}, {('stud','hole')[end]!r}, {anchor!r}, {offsets!r})"
    variables=[f'v{r.exprs[i]}' if isinstance(r.exprs[i],int) else '_' for i in indices]
    line='    '+', '.join(variables)+(',' if len(variables)==1 else '')+' = '+lookup+'\n'
    body=f"def {name}({', '.join(names)}):\n"+line+r.body.split('\n',1)[1]
    return SimpleNamespace(name=name,cols=cols,body=body,topology=r.topology,base=r.name,key=k)
def option(r,o):
    args=[repr('p'+str(i)) for i in o.nodes]+[o.values[i] for i in r.cols]
    call=f"{r.name}({', '.join(args)}, slots={o.slots!r})"
    return o.gross-chars(call),call,o

stems=list(json.loads(Path('data/bricknet/part_names.json').read_text()));vocab={s:i for i,s in enumerate(stems)}
splits=datasets('large')
rows=[json.loads(Path('results/cohort_gallery/cohorts.json').read_text())['large']['rows'],json.loads(Path('results/induced_graph_rules/summary.json').read_text())['heldout_rows']]

dest=Path(__file__).resolve().parent
prior=json.loads((dest/'candidate_seed.json').read_text())
oldkeys={(b,k[0],k[1],tuple(k[2]),tuple(map(tuple,k[3]))) for b,k in prior.values()}
def form_options(groups,training):
    options=offers(base,groups)
    ss=[]
    for r in base:
        matches=defaultdict(list)
        for _,_,o in options[r.name]:
            for k in sigs(o,specs[r.name]):
                if training or (r.name,k) in named:matches[k].append(o)
        if training:
            proposals=[]
            for k,hits in matches.items():
                if len({o.row for o in hits})<2 or len({o.values[:r.topology[0]] for o in hits})<2:continue
                v=wrap(r,k,'s0000')
                # Rank by potential argument savings on the training matches.
                diff=len(r.cols)-len(v.cols)
                proposals.append((len(hits)*diff,k))
            extra={k for _,k in sorted(proposals,reverse=True)[:5]}
            for _,k in sorted(proposals):
                if k not in extra and (r.name,*k) not in oldkeys:continue
                name=f's{len(named):04}';v=wrap(r,k,name); named[r.name,k]=v
                _,end,anchor,off=k
                key=(end,anchor,off)
                fid=helpers.setdefault(key,f'f{len(helpers):03}')
                lookup=re.search(r'locate\(([^,]+), [^\n]+',v.body)
                v.body=v.body[:lookup.start()]+fid+'('+lookup.group(1)+')'+v.body[lookup.end():]
                v.dep=key
        for k,hits in matches.items():
            if (r.name,k) in named:
                v=named[r.name,k]
                options[v.name]=[x for o in hits if (x:=option(v,o))[0]>0]
    return options
def defs_for(active):
    keys={v.dep for v in active if hasattr(v,'dep')}
    return ''.join(v.body for v in active)+('' if not keys else helper+'\n'+''.join(hdefs[k] for k in helpers if k in keys))
def optimize(opts,seed,tag):
    index={r.name:i for i,r in enumerate(pool)}
    order=sorted(((-g,c,o.row,index[r.name],o.nodes) for r in pool for g,c,o in opts[r.name]))
    rid={row:i for i,row in enumerate(ids)}
    lines=[f'{len(pool)} {len(helpers)} {len(ids)} {len(order)} {len(helper.encode())+1}']
    hi={k:i for i,k in enumerate(helpers)}
    lines += [f"{hi.get(getattr(r,'dep',None),-1)} {len(r.body.encode())} {int(r.name in seed)}" for r in pool]
    lines += [str(len(hdefs[k].encode())) for k in helpers]
    for mg,_,row,r,nodes in order:
        assert max(nodes)<100000 and len(nodes)<=4
        lines.append(' '.join(map(str,[r,-mg,rid[row],len(nodes),*nodes])))
    res=subprocess.run([str(dest/'search')],input='\n'.join(lines),text=True,capture_output=True,check=True)
    return [[pool[int(i)] for i in line.split()] for line in res.stdout.splitlines()]
helpers={};named={};stats={}
for si,(graphs,ids) in enumerate(zip(splits,rows)):
    groups,programs=load_records(graphs,ids,stems)
    if si==0:
        base=propose(groups);specs={r.name:spec(r) for r in base}
    opts=form_options(groups,si==0)
    if si==0:
        orig,_=prune_after_packing(base,opts);pool=base+list(named.values())
        hdefs={k:f"def {name}(stem):\n    return locate(stem, {('stud','hole')[k[0]]!r}, {k[1]!r}, {k[2]!r})\n" for k,name in helpers.items()}
        print('search',len(pool),len(helpers),flush=True)
        plain,joint=optimize(opts,{r.name for r in orig},'seed')
        warm={v.name for (b,k),v in named.items() if (b,*k) in oldkeys}
        _,joint2=optimize(opts,warm|{r.name for r in orig},'warm')
        def score(rs):return sum(x[0] for x in global_pack(rs,opts))-len(defs_for(rs).encode())
        print('train alternatives',[(len(a),score(a)) for a in (orig,plain,joint,joint2)],flush=True)
        frozen=max((plain,joint,joint2),key=score)
    for v in frozen+plain:opts.setdefault(v.name,[])
    batch=global_pack(frozen,opts);library=defs_for(frozen)
    env={};emitted=[]
    def part(n,stem,color):emitted.append(f'part({n!r}, {stem!r}, color={color!r})')
    def connect(a,p,b,q,kind,yaw):emitted.append(f'connect({a!r}, {p}, {b!r}, {q}, {kind!r}, yaw={yaw!r})')
    env.update(part=part,connect=connect)
    exec(library,env)
    byrow=defaultdict(list);count=Counter();examples={};net=0
    for gain,c,o in batch:
        byrow[o.row].append((c,o))
        count[c.split('(')[0]]+=1
        examples.setdefault(c.split('(')[0],dict(row=o.row,nodes=o.nodes,values=o.values))
    total=0
    for row,g in zip(ids,graphs):
        lines=programs[row];rebuilt=lines.copy();occupied=set()
        short=[]
        for call,o in byrow[row]:
            name,args,kw=arguments(call)
            assert occupied.isdisjoint(o.slots);occupied.update(o.slots)
            emitted.clear();env[name](*args)
            for s,line in zip(kw['slots'],emitted,strict=True):rebuilt[s]=line
            short.append(call)
        out=interpret('\n'.join(rebuilt),vocab)
        assert all(v.dtype==out[k].dtype and v.shape==out[k].shape and v.tobytes()==out[k].tobytes() for k,v in g.items())
        raw=sum(map(chars,lines));total+=raw
        net+=raw-sum(map(chars,short+[l for i,l in enumerate(lines) if i not in occupied]))
    spatial={v.name:v for v in frozen if hasattr(v,'dep')};uses=defaultdict(list)
    for g,c,o in batch:
        v=spatial.get(c.split('(')[0])
        if v:
            node,end,anc,off=v.key; ids2=tuple(int(o.values[i]) for i in specs[v.base][node,end])
            uses[helpers[v.dep]].append((o.row,v.base,v.name,o.nodes,o.values[node],ids2))
    control=global_pack(plain,opts)
    stats[si]=dict(raw=total,net=net-len(library.encode()),gross=net,lib=len(library.encode()),plain=sum(x[0] for x in control)-len(defs_for(plain).encode()),calls=len(batch),verified=len(graphs),rules=len(frozen),special=len(spatial),helpers=len({v.dep for v in spatial.values()}),uses=uses)
    print(si,{k:v for k,v in stats[si].items() if k!='uses'},flush=True)
(dest/'library.py').write_text(library)
(dest/'results.json').write_text(json.dumps(stats))
