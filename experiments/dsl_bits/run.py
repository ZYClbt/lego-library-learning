from pathlib import Path
import sys
out=Path(__file__).resolve().parent
previous=out.parent/'elastic_spatial'
sys.path.insert(0,str(previous))
source=previous/'elastic.py'
exec(compile(source.read_text().replace('folder = Path(__file__).resolve().parent','folder = previous').split('train,test=datasets')[0],str(source),'exec'))
import wire as w
import functools,struct
w.catalog_setup(len(stems))
target=nested(json.loads((previous/'target_probe.json').read_text())['pattern'])
def frozen_patterns(path):return [nested(x) for x in json.loads(path.read_text())['patterns'].values()]
def fields(r):
    n,edges=r.topology;types=w.field_types(n,len(edges));defs=[]
    for t,x in zip(types,r.exprs):
        if isinstance(x,int):defs.append((True,r.cols.index(x)))
        else:
            val=ast.literal_eval(x);defs.append((False,vocab[val] if t=='stem' else val))
    return n,edges,defs
def length(fn,*args):
    s=w.Writer();fn(s,*args);return len(s.data)
def primitive_edge(s,n,datum=None):
    a,p,b,q,k,y,flip,rot=datum or (0,0,0,0,0,0.,False,(0.,0.,0.))
    a=s.code(a,w.width(n));p=w.gamma(s,p);b=s.code(b,w.width(n));q=w.gamma(s,q)
    k=s.code(k,3);y=w.real(s,y);flip=s.code(int(flip),1)
    rot=tuple(w.real(s,z) for z in rot) if s.code(int(struct.pack('>ddd',*rot)!=bytes(24)),1) else (0.,0.,0.)
    return a,p,b,q,k,y,flip,rot
def graph_fields(g):
    nodes=list(zip(map(int,g['part_ids']),map(int,g['colors'])))
    edges=[(*map(int,t),int(k),float(y),bool(f),tuple(map(float,rot))) for t,k,y,f,rot in zip(g['edge_idx'],g['edge_kind'],g['edge_yaw'],g['edge_flip'],g['edge_rot'])]
    return nodes,edges

def eligible(rule):
    n,edges,fs=rule;groups=defaultdict(list)
    for j,edge in enumerate(edges):
        for end,node in enumerate(edge):
            groups[2*node+end].append(2*n+3*j+end)
    return {k:v for k,v in groups.items() if len({fs[c][1] for c in v if fs[c][0]})>=2}

def library(s,rs,hs):
    nd=w.gamma(s,len(rs));nh=w.gamma(s,len(hs));out_r={};out_h={}
    for i in range(nd):
        key=s.code(sorted(rs)[i] if rs else 0,8)
        out_r[key]=w.construct(s,rs.get(key))
    for i in range(nh):
        key=s.code(sorted(hs)[i] if hs else 0,5)
        out_h[key]=w.pattern(s,hs.get(key))
    return out_r,out_h

def model(s,rs,hs,data=None,batch=()):
    nodes,edges=data or ([],[]);read=isinstance(s,w.Reader)
    n=w.gamma(s,len(nodes));e=w.gamma(s,len(edges))
    restored_n=[None]*n;restored_e=[None]*e
    by_node={min(o.nodes):(r,ch,o) for _,r,ch,o in batch}
    for first in range(n):
        if restored_n[first] is not None:continue
        if not s.code(int(first in by_node),1):
            v,c=(0,0) if read else nodes[first]
            restored_n[first]=(w.typed(s,'stem',v),w.gamma(s,c));continue
        r,ch,o=(0,(),None) if read else by_node[first]
        r=s.code(r,8);nn,top,fs=rs[r];ee=len(top);groups=eligible(rs[r])
        primary=s.code(0 if read else o.nodes.index(first),w.width(nn))
        ns=[first if j==primary else s.code(0 if read else o.nodes[j],w.width(n)) for j in range(nn)]
        slots=[s.code(0 if read else o.slots[nn+j]-n,w.width(e)) for j in range(ee)]
        choices={}
        if s.code(int(bool(ch)),1):
            count=s.code(int(len(ch)==2),1)+1
            for j in range(count):
                k,idx=(0,0) if read else ch[j]
                k=sorted(groups)[s.code(0 if read else sorted(groups).index(k),w.width(len(groups)))]
                choices[k]=s.code(idx,5)
        omit={fs[c][1] for k in choices for c in groups[k] if fs[c][0]}
        vals={};types=w.field_types(nn,ee)
        for pos,(variable,x) in enumerate(fs):
            if variable and x not in omit and x not in vals:
                v=0 if read else ast.literal_eval(o.values[pos])
                if not read and types[pos]=='stem':v=vocab[v]
                vals[x]=w.typed(s,types[pos],v)
        def value(j):return vals[fs[j][1]] if fs[j][0] else fs[j][1]
        for k,idx in choices.items():
            ids=spatial.ports(stems[value(k//2)],k%2,hs[idx])
            for pos,port in zip(groups[k],ids,strict=True):
                if fs[pos][0]:vals.setdefault(fs[pos][1],port)
                assert value(pos)==port
        for j,node in enumerate(ns):restored_n[node]=(value(j),value(nn+j))
        for j,((a,b),slot) in enumerate(zip(top,slots)):
            i=2*nn+3*j;restored_e[slot]=(ns[a],value(i),ns[b],value(i+1),0,value(i+2),False,(0.,0.,0.))
    for i in range(e):
        if restored_e[i] is None:restored_e[i]=primitive_edge(s,n,None if read else edges[i])
    return restored_n,restored_e

def bitvalues(r,o):
    n,top=base[r].topology;types=w.field_types(n,len(top))
    return {c: (w.CATALOG_BITS if types[c]=='stem' else (2 if float(o.values[c])==0 else 65) if types[c]=='yaw' else w.bits(int(o.values[c]))) for c in base[r].cols}

def matches_for(rule,o):
    return all(o.values[i]==(o.values[x] if isinstance(x,int) else x) for i,x in enumerate(rule.exprs))
def matching(groups):
    return [[o for _,_,o in groups.get(r.topology,()) if matches_for(r,o)] for r in base]

def discover(options):
    candidates=defaultdict(dict); rows_seen=defaultdict(set)
    for r,occ in enumerate(options):
        for o in occ:
            for k,stem,ids,peers,cols in blocks(base[r],o):
                savings=sum(w.bits(int(o.values[c])) for c in cols)-7
                if savings<=0:continue
                for key in projected(stem,k%2,ids):
                    h=(o.row,o.nodes[k//2],k%2,ids)
                    candidates[key][h]=savings;rows_seen[key].add(o.row)
    scores=[]
    for p,h in candidates.items():
        if len(rows_seen[p])>=2:scores.append((sum(h.values())-5-length(w.pattern,p),p))
    return sorted(scores,reverse=True)
@lru_cache(None)
def helpers(stem,end,ids):
    matched=[]
    for i,p in enumerate(pool):
        if len(ids)!=len(p[2]):continue
        try:res=spatial.ports(stem,end,p)
        except ValueError:continue
        if res==ids:matched.append(i)
    return matched

def records(options,data):
    rec=[];raw={}
    for row,(ns,es) in data.items():
        raw[row]=[1+w.CATALOG_BITS+w.bits(c) for _,c in ns]+[length(primitive_edge,len(ns),v) for v in es]
    for r,occ in enumerate(options):
        rule=base[r];group=eligible(defs[r])
        for o in occ:
            n=len(o.nodes);N=len(data[o.row][0]);E=len(data[o.row][1]);costs=bitvalues(r,o)
            gain=sum(raw[o.row][s] for s in o.slots)-(1+8+w.width(n)+(n-1)*w.width(N)+(len(o.slots)-n)*w.width(E)+1+sum(costs.values()))
            if gain>0:rec.append((gain,r,(),o))
            bs=[]
            for k,stem,ids,peers,cols in blocks(rule,o):
                for i in helpers(stem,k%2,ids):
                    bs.append((k,i,cols))
            for combo in itertools.chain(((x,) for x in bs),itertools.combinations(bs,2)):
                if len({k for k,i,c in combo})!=len(combo):continue
                ch=tuple(sorted((k,i) for k,i,c in combo))
                saved=sum(costs[c] for c in set.union(*(c for k,i,c in combo)))-1-len(combo)*(5+w.width(len(group)))
                if saved>0 and gain+saved>0:rec.append((gain+saved,r,ch,o))
    return sorted(rec,key=lambda x:(-x[0],x[1],x[2],x[3].row,x[3].slots))

def target_call(r,ch):
    return base[r].name=='r046' and (3,target_id) in ch
def pack(rr,rs,hs):
    used=defaultdict(set);out=[]
    for g,r,ch,o in rr:
        if r in rs and all(i in hs for _,i in ch) and used[o.row].isdisjoint(o.nodes):
            out.append((g,r,ch,o));used[o.row].update(o.nodes)
    return out
def select(rr,initial):
    rid={row:i for i,row in enumerate(rows[0])}
    vals=[f'{len(base)} {len(pool)} {len(rid)} {len(rr)} 0']
    vals += [f'{8+length(w.construct,d)} {int(i in initial[0])}' for i,d in enumerate(defs)]
    vals += [f'{5+length(w.pattern,p)} {int(i in initial[1])}' for i,p in enumerate(pool)]
    for g,r,ch,o in rr:
        mask=sum(1<<i for i in {i for _,i in ch})
        vals.append(' '.join(map(str,(r,mask,g,rid[o.row],len(o.nodes),*o.nodes))))
    out=subprocess.run([os.environ['LEGO_SELECTOR']],input='\n'.join(vals),text=True,capture_output=True,check=True)
    sc,*on=map(int,out.stdout.split());rs={i for i in on if i<len(base)};hs={i-len(base) for i in on if i>=len(base)}
    return sc,rs,hs

def measure(data,rr,rs,hs):
    batch=pack(rr,rs,hs);byrow=defaultdict(list)
    for h in batch:byrow[h[3].row].append(h)
    wr=w.Writer();lr,lh=library(wr,{r:defs[r] for r in rs},{i:pool[i] for i in hs});lib=len(wr.data)
    w.gamma(wr,len(data));raw=2+w.bits(len(data))
    for row,datum in data.items():
        model(wr,lr,lh,datum,byrow[row]);raw+=length(model,{}, {},datum)
    rd=w.Reader(wr.data);lr,lh=library(rd,{},{});assert w.gamma(rd)==len(data)
    for datum in data.values():
        ns,es=model(rd,lr,lh)
        assert ns==datum[0] and len(es)==len(datum[1])
        for a,b in zip(es,datum[1]):
            assert a[:5]==b[:5] and a[6]==b[6] and struct.pack('>dddd',a[5],*a[7])==struct.pack('>dddd',b[5],*b[7])
    assert rd.pos==len(wr.data)
    assert raw-len(wr.data)==sum(g for g,*_ in batch)-lib+2
    hits=[h for h in batch if target_call(h[1],h[2])]
    return dict(raw=raw,total=len(wr.data),net=raw-len(wr.data),lib=lib,rules=len(rs),helpers=len(hs),calls=len(batch),target_calls=len(hits),target_models=len({o.row for _,_,_,o in hits}),endpoint_helper_calls=sum(i==target_id for _,r,ch,o in batch for _,i in ch),r046_calls=sum(base[r].name=='r046' for _,r,ch,o in batch),verified=len(data))
experiment={}
train,test=datasets('large')
for split,gs in enumerate((train,test)):
    ids=rows[split];data={row:graph_fields(g) for row,g in zip(ids,gs,strict=True)}
    groups,_=load_records(gs,ids,stems)
    if not split:
        base=propose(groups);defs=[fields(r) for r in base]
    opts=matching(groups)
    if not split:
        ranked=discover(opts)
        old=json.loads((previous/'frozen.json').read_text())
        history=frozen_patterns(previous/'frozen.json')+frozen_patterns(previous.parent/'adaptive_spatial'/'frozen.json')
        pool=list(dict.fromkeys(history+[p for val,p in ranked if val>0]))[:26]
        rank=next((j for j,(val,p) in enumerate(ranked,1) if p==target),None)
        automatic=target in pool
        if not automatic:pool.append(target)
        target_id=pool.index(target)
        print('proposal',len(ranked),rank,automatic,len(pool),flush=True)
        oldrs={i for i,r in enumerate(base) if r.name in old['rules']};oldhs={pool.index(p) for p in frozen_patterns(previous/'frozen.json')}
    rr=records(opts,data)
    blocked=[v for v in rr if not target_call(v[1],v[2])]
    if not split:
        lib={}
        for label,options in [('all',rr),('forbid_pair',blocked)]:
            starts=[(oldrs,oldhs),(set(range(len(base))),set(range(len(pool))))]
            candidates=[select(options,start) for start in starts]
            sc,rs,hs=max(candidates,key=lambda x:x[0]);lib[label]=(rs,hs)
            print(label,sc,len(rs),len(hs),flush=True)
        lib['python_frozen']=oldrs,oldhs
        rs,hs=lib['all']
        (out/'frozen.json').write_text(json.dumps(dict(policies={k:dict(rules=sorted(r),helpers=sorted(h)) for k,(r,h) in lib.items()},patterns=pool,target_id=target_id,rank=rank,automatically_shortlisted=automatic),indent=2))
    for label,(rs,hs) in lib.items():
        options=blocked if label=='forbid_pair' else rr
        m=measure(data,options,rs,hs);experiment[f'{split}_{label}']=m
        print(split,label,m,flush=True)
    rs,hs=lib['all']
    experiment[f'{split}_disable_pair']=measure(data,blocked,rs,hs)
    batch=pack(rr,rs,hs)
    semantic=[];targetexamples=[]
    for gain,r,ch,o in batch:
        for role,i in ch:
            if i!=target_id:continue
            for k,stem,ports,peers,_ in blocks(base[r],o):
                if k!=role or len(set(peers))!=2:continue
                left,right=peers
                if base[r].exprs[left]!=base[r].exprs[right]:continue
                xyz=np.array(list(spatial.grid(stem,k%2).values()))
                if np.ptp(xyz[:,0])<np.ptp(xyz[:,2]):continue
                semantic.append((o.row,base[r].name))
                targetexamples.append(dict(row=o.row,rule=base[r].name,nodes=o.nodes,base=stem,ports=ports,children=[ast.literal_eval(o.values[x]) for x in peers]))
    experiment[f'{split}_geometry']=dict(calls=len(semantic),models=len({row for row,r in semantic}),rules=dict(Counter(r for row,r in semantic)),examples=targetexamples[:3])
    (out/'metrics.json').write_text(json.dumps(experiment,indent=2))
