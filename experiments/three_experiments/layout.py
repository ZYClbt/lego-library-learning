from common import *
import types
c=types.ModuleType('chain_layout')
path=root.parent/'dsl_hierarchy'/'chains.py'
c.__file__=str(path);exec(compile(path.read_text().rsplit('run_extra()',1)[0],str(path),'exec'),c.__dict__)
import inspect,itertools,struct
w=c.w
def contact_layout(s,layout=()):
    read=isinstance(s,w.Reader);result=[]
    for i in range(w.gamma(s,max(0,len(layout)-1))+1):
        d,l,pa,r,pb,yaw=(0,0,0,0,0,bytes(8)) if read else layout[i]
        result.append((s.code(d,1),w.gamma(s,l),w.gamma(s,pa),w.gamma(s,r),w.gamma(s,pb),struct.pack('>d',w.real(s,struct.unpack('>d',yaw)[0]))))
    return tuple(result)
def shape(edges,left,right,slots):
    left_roles={v:i for i,v in enumerate(left)};right_roles={v:i for i,v in enumerate(right)};layout=[]
    for ix in slots:
        a,pa,b,pb,_,y,_,_=edges[ix]
        if a in left_roles:v=(0,left_roles[a],pa,right_roles[b],pb,struct.pack('>d',y))
        else:v=(1,left_roles[b],pb,right_roles[a],pa,struct.pack('>d',y))
        layout.append(v)
    return tuple(layout)
def layout_arg(s,known,layout=()):
    if not known:new=True
    else:new=s.code(int(layout not in known),1)
    if new:
        layout=contact_layout(s,layout);known.append(layout);return layout
    return known[s.code(known.index(layout) if isinstance(s,w.Writer) else 0,w.width(len(known)))]
# Use exactly the same instruction and charging conventions in all three families.
c.__dict__.update(layout_arg=layout_arg,shape=shape)
code=inspect.getsource(c.production).replace('    count=w.gamma','    if s.code(int(not seam),1):return mode,a,a,()\n    count=w.gamma')
exec(code,c.__dict__)
code=inspect.getsource(c.schedule).replace('        def extend(index):','        known=[]\n        def extend(index):').replace('            for z,(d,l,pa,r,pb,y) in enumerate(seam):','''            layout=seam
            if not layout:
                observed=() if read else shape(encoding_edges,tree.children[index-1].nodes,tree.children[index].nodes,tree.seams[index-1])
                layout=layout_arg(s,known,observed)
            for z,(d,l,pa,r,pb,y) in enumerate(layout):''')
exec(code,c.__dict__)
old_gain=c.gain
def gain(st,path,slots,key):
    if key[3]:return old_gain(st,path,slots,key)
    cost=w.Writer();known=[]
    for left,right,indices in zip(path,path[1:],slots):
        layout_arg(cost,known,shape(st.edges,st.units[left].nodes,st.units[right].nodes,indices))
    return c.marginal(st,path,slots,key[0])-(w.CATALOG_BITS if key[1][0]=='v' else 0)-len(cost.data)
c.gain=gain
def candidates(st):
    result=c.defaultdict(list)
    for key,edges in st.proposals([]).items():
        _,a,b,fields=key
        if a!=b or a[0]=='h':continue
        signatures=[fields]
        if family>=1:signatures.append(tuple((d,l,-1,r,-1,y) for d,l,pa,r,pb,y in fields))
        if family>=2:signatures.append(())
        for seam in signatures:
            for sym in ((a,('v',0)) if a[0]=='p' else (a,)):
                result[sym,seam].extend(edges)
    return result
c.candidates=candidates

def run_layout_comparison():
    global family
    sets=datasets();result={}
    for family in range(3):
        defs,st,gains=c.learn(*sets[0][:2],[0,1])
        train=c.evaluate(sets[0],st,defs,prior['0_all']);assert sum(gains)==train['delta']
        vs=c.initial(*sets[1][:2]);options=c.options(vs)
        for i,key in enumerate(defs):
            for row,hits in c.available_hits(vs,options,key).items():c.apply_hits(vs[row],hits,i)
        val=c.evaluate(sets[1],vs,defs,prior['1_all'])
        result[family]=dict(defs=defs,train=train,heldout=val)
        print(family,len(defs),train['delta'],val['delta'],[i for i,v in enumerate(defs) if not v[3]],flush=True)
        dump('layout.json',result)

if __name__ == "__main__":
    run_layout_comparison()
