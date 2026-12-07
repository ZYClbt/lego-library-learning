"""Controlled experiment: a two-unit macro versus self-recursive Repeat(U,k)."""
from pathlib import Path
source=Path(__file__).with_name('run.py')
exec(compile(source.read_text().split("if __name__=='__main__'")[0],str(source),'exec'))
fixed_production=production
def production(s,p=None):
    mode,a,b,seam=p or (0,('p',0),('p',0),())
    mode=s.code(mode,1)
    if s.code(int(a[0]=='v'),1):a=('v',0)
    else:a=leaf_ref(s,a)
    read=isinstance(s,w.Reader)
    count=w.gamma(s,max(0,len(seam)-1))+1;result=[]
    for j in range(count):
        d,l,pa,r,pb,y=(0,0,0,0,0,bytes(8)) if read else seam[j]
        d=s.code(d,1);l=w.gamma(s,l);r=w.gamma(s,r)
        pa=-1 if s.code(int(pa==-1),1) else w.gamma(s,pa)
        pb=-1 if s.code(int(pb==-1),1) else w.gamma(s,pb)
        y=b'' if s.code(int(not y),1) else struct.pack('>d',w.real(s,struct.unpack('>d',y)[0]))
        result.append((d,l,pa,r,pb,y))
    return mode,a,a,tuple(result)

def schedule(s,N,E,defs,flat_defs,roots):
    anchors={};joints={};read=isinstance(s,w.Reader);num=w.gamma(s,len(roots))
    for j in range(num):
        tree=None if read else roots[j];idx=s.code(tree.sym[1] if tree else 0,8)
        rec,a,_,seam=defs[idx]
        if a[0]=='v':a=('p',s.code(0 if read else tree.children[0].sym[1],w.CATALOG_BITS))
        k=(1+w.gamma(s,0 if read else len(tree.children)-1)) if rec else 2
        def child(index):
            anchor=s.code(0 if read else min(tree.children[index].nodes),w.width(N))
            assert anchor not in anchors;anchors[anchor]=a
            return anchor
        def extend(index):
            if index==0:return child(0)
            previous_anchor=extend(index-1)
            new_anchor=child(index)
            for z,(d,l,pa,r,pb,y) in enumerate(seam):
                slot=s.code(0 if read else tree.seams[index-1][z],w.width(E))
                original=None if read else encoding_edges[slot]
                if pa<0:pa=w.gamma(s,0 if read else original[3 if d else 1])
                if pb<0:pb=w.gamma(s,0 if read else original[1 if d else 3])
                yaw=struct.unpack('>d',y)[0] if y else w.real(s,0 if read else original[5])
                endpoints=((previous_anchor,l),pa,(new_anchor,r),pb)
                if d:endpoints=(endpoints[2],pb,endpoints[0],pa)
                assert slot not in joints;joints[slot]=(*endpoints,yaw)
            return new_anchor
        extend(k-1)
    return anchors,joints

old_hmodel=hierarchical_model
def hierarchical_model(s,rs,hs,defs,roots=(),data=None,batch=()):
    global encoding_edges
    encoding_edges=data[1] if data is not None else None
    return old_hmodel(s,rs,hs,defs,roots,data,batch)

def candidates(st):
    result=defaultdict(list)
    for pair,edges in st.proposals([]).items():
        _,a,b,fields=pair
        if a!=b or a[0]=='h':continue
        for ports,yaw in itertools.product((False,True),repeat=2):
            seam=tuple((d,l,-1 if ports else pa,r,-1 if ports else pb,b'' if yaw else y) for d,l,pa,r,pb,y in fields)
            for symbol in ((a,('v',0)) if a[0]=='p' else (a,)):
                result[(symbol,seam)].extend(edges)
    return result

def gain(st,path,slots,key):
    rec,a,_,fields=key
    total=marginal(st,path,slots,rec)-(w.CATALOG_BITS if a[0]=='v' else 0)
    for seam in slots:
        for z,i in enumerate(seam):
            d,_,pa,_,pb,y=fields[z];edge=st.edges[i]
            if pa<0:total-=w.bits(edge[3 if d else 1])
            if pb<0:total-=w.bits(edge[1 if d else 3])
            if not y:total-=2 if edge[5]==0 else 65
    return total

def options(states):
    return {row:candidates(st) for row,st in states.items()}

def available_hits(states,opts,key):
    rec,a,_,seam=key;hits={}
    for row,all_edges in opts.items():
        st=states[row]
        edges=[edge for edge in all_edges.get((a,seam),[]) if all(i in st.units and st.units[i].sym[0]!='h' for i in edge[:2])]
        if edges:
            chosen=[(p,s) for p,s in matches(edges,rec) if gain(st,p,s,key)>0]
            if chosen:hits[row]=chosen
    return hits

def learn(data,byrow,family,cap=32):
    st=initial(data,byrow);opts=options(st)
    keys={(rec,a,a,seam) for d in opts.values() for a,seam in d for rec in family}
    defs=[];gains=[]
    for step in range(cap):
        best=0;winner=None
        for key in sorted(keys):
            across=available_hits(st,opts,key)
            if len(across)<2:continue
            lens={len(p) for hits in across.values() for p,s in hits}
            if key[0] and (len(lens)<2 or max(lens)<3):continue
            value=sum(gain(st[row],p,s,key) for row,hits in across.items() for p,s in hits)
            value-=length(production,key)+w.bits(step+1)-(w.bits(step) if step else 0)
            if not step:value-=len(st)
            value-=sum(w.bits(st[row].roots+len(hits))-w.bits(st[row].roots) for row,hits in across.items())
            if value>best:best=value;winner=key;wh=across
        if not winner:break
        keys.remove(winner);defs.append(winner);gains.append(best)
        for row,hits in wh.items():apply_hits(st[row],hits,step)
    return defs,st,gains

def run_extra():
    sets=[]
    for i in (0,1):
        with open(f'.cache/lego/hierarchy_{i}.pkl','rb') as f:sets.append(pickle.load(f))
    prior=json.loads((baseline/'metrics.json').read_text());res={}
    for name,family in [('pair',[0]),('self',[1]),('both',[0,1])]:
        ds,st,gs=learn(*sets[0][:2],family)
        tm=evaluate(sets[0],st,ds,prior['0_all']);assert sum(gs)==tm['delta'],(gs,tm)
        vs=initial(*sets[1][:2]);opts=options(vs)
        for i,key in enumerate(ds):
            for row,hits in available_hits(vs,opts,key).items():apply_hits(vs[row],hits,i)
        vm=evaluate(sets[1],vs,ds,prior['1_all'])
        print(name,len(ds),tm['delta'],vm['delta'],[i for i,p in enumerate(ds) if p[0]],flush=True)
        res[name]=dict(definitions=ds,train=tm,heldout=vm,gains=gs)
        (here/'chain_results.json').write_text(json.dumps(res,default=lambda x:x.hex() if isinstance(x,bytes) else int(x),indent=2))
run_extra()
