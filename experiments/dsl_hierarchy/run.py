"""Mine connected compositions over frozen base-DSL calls and remaining parts."""
import sys,pickle,copy,itertools,json,struct
from pathlib import Path
from collections import defaultdict,Counter
from dataclasses import dataclass
here=Path(__file__).resolve().parent
baseline=here.parent/'dsl_bits'
sys.path.insert(0,str(baseline))
source=baseline/'run.py'
exec(compile(source.read_text().split('experiment={}')[0].replace('out=Path(__file__).resolve().parent','out=baseline'),str(source),'exec'))

def leaf_ref(s,key=('p',0)):
    t,i=key;tag=s.code(('p','r','h').index(t),2)
    return ('p','r','h')[tag],s.code(i,w.CATALOG_BITS if tag==0 else 8)

# A seam contains signed orientation, local node roles, ports and the exact yaw.
def production(s,p=None):
    read=isinstance(s,w.Reader)
    mode,a,b,seam=p or (0,('p',0),('p',0),())
    mode=s.code(mode,1);a=leaf_ref(s,a);b=a if mode else leaf_ref(s,b)
    num=w.gamma(s,max(0,len(seam)-1))+1;edges=[]
    for i in range(num):
        d,l,pa,r,pb,y=(0,0,0,0,0,bytes(8)) if read else seam[i]
        edges.append((s.code(d,1),w.gamma(s,l),w.gamma(s,pa),w.gamma(s,r),w.gamma(s,pb),struct.pack('>d',w.real(s,struct.unpack('>d',y)[0]))))
    return mode,a,b,tuple(edges)

@dataclass
class Unit:
    sym:tuple
    nodes:tuple
    children:tuple=()
    seams:tuple=()

class State:
    def __init__(self,data,batch):
        ns,edges=data;self.N=len(ns);self.E=len(edges);self.edges=edges
        self.units={};self.roots=0
        covered=set()
        for _,r,_,o in batch:
            self.units[min(o.nodes)]=Unit(('r',r),o.nodes)
            covered.update(o.slots)
        for i,(stem,_) in enumerate(ns):
            if i not in covered:self.units[i]=Unit(('p',stem),(i,))
        self.available={i for i in range(len(edges)) if i+self.N not in covered}
        self.edgecost=[length(primitive_edge,self.N,edge) for edge in edges]

    def proposals(self,definitions):
        owner={node:(key,j) for key,u in self.units.items() for j,node in enumerate(u.nodes)}
        pairs=defaultdict(list)
        for slot in sorted(self.available):
            node,pa,other,pb,kind,y,flip,rot=self.edges[slot]
            x,l=owner[node];z,r=owner[other]
            if x==z:continue
            if x>z:x,z=z,x;l,r=r,l;pa,pb=pb,pa;d=1
            else:d=0
            item=(d,l,pa,r,pb,struct.pack('>d',y))
            pairs[x,z].append((item,slot) if not(kind or flip or struct.pack('>ddd',*rot)!=bytes(24)) else None)
        options=defaultdict(list)
        for (x,z),es in pairs.items():
            if None in es:continue
            a=self.units[x].sym;b=self.units[z].sym
            if any(t=='h' and definitions[i][0] for t,i in (a,b)):continue
            es.sort();back=sorted(((1-d,r,pb,l,pa,y),slot) for (d,l,pa,r,pb,y),slot in es)
            if (b,a,back)<(a,b,es):x,z=z,x;a,b=b,a;es=back
            key=(0,a,b,tuple(field for field,slot in es))
            options[key].append((x,z,tuple(slot for field,slot in es)))
        return options

def matches(edges,recur):
    if not recur:
        taken=set()
        for x,y,slots in sorted(edges):
            if x not in taken and y not in taken:
                taken.update((x,y));yield (x,y),(slots,)
        return
    adj=defaultdict(list);incoming=set()
    for x,y,s in sorted(edges):adj[x].append((y,s));incoming.add(y)
    taken=set()
    for start in sorted(adj,key=lambda x:(x in incoming,x)):
        if start in taken:continue
        path=[start];seams=[];seen={start}
        while True:
            step=next(((y,s) for y,s in adj.get(path[-1],[]) if y not in taken and y not in seen),None)
            if step is None:break
            y,s=step;path.append(y);seen.add(y);seams.append(s)
        if seams:
            taken.update(path);yield tuple(path),tuple(seams)

def leaf_credit(state,u):
    if u.sym[0]=='h':return 8
    return 1+(w.CATALOG_BITS if u.sym[0]=='p' else 8)-w.width(state.N)

def marginal(state,path,seams,recur):
    gain=sum(leaf_credit(state,state.units[i]) for i in path)-8
    gain+=sum(state.edgecost[s]-w.width(state.E) for link in seams for s in link)
    if recur:gain-=w.bits(len(path)-1)
    return gain

def apply_hits(state,hits,idx):
    for path,seams in hits:
        children=tuple(state.units.pop(i) for i in path)
        nodes=tuple(n for u in children for n in u.nodes)
        state.units[min(nodes)]=Unit(('h',idx),nodes,children,seams)
        state.roots+=1-sum(u.sym[0]=='h' for u in children)
        for link in seams:state.available.difference_update(link)

def initial(data,byrow):
    return {row:State(d,byrow.get(row,[])) for row,d in data.items()}

def train(data,byrow,mode,cap=32):
    states=initial(data,byrow);defs=[];history=[]
    for step in range(cap):
        offers=defaultdict(dict)
        for row,st in states.items():
            for pair,edges in st.proposals(defs).items():
                if mode=='single' and ('h' in (pair[1][0],pair[2][0])):continue
                for rec in ([0,1] if mode=='recursive' and pair[1]==pair[2] else [0]):
                    key=(rec,*pair[1:]);hits=[h for h in matches(edges,rec) if marginal(st,*h,rec)>0]
                    if hits:offers[key][row]=hits
        best=0;winner=None
        for key,across in offers.items():
            if len(across)<2:continue
            lens={len(path) for hits in across.values() for path,seams in hits}
            if key[0] and (len(lens)<2 or max(lens)<3):continue
            gain= -length(production,key)-(w.bits(step+1)-(w.bits(step) if step else 0))
            if not step:gain-=sum(w.bits(0) for _ in states)
            for row,hits in across.items():
                st=states[row];delta=0
                for path,seams in hits:
                    gain+=marginal(st,path,seams,key[0]);delta+=1-sum(st.units[i].sym[0]=='h' for i in path)
                gain-=w.bits(st.roots+delta)-w.bits(st.roots)
            if gain>best or (gain==best and winner is not None and key<winner):best=gain;winner=key
        if winner is None:break
        for row,hits in offers[winner].items():apply_hits(states[row],hits,step)
        defs.append(winner);history.append(best)
    return defs,states,history

def transfer(data,byrow,defs):
    states=initial(data,byrow)
    for i,(rec,a,b,edges) in enumerate(defs):
        for st in states.values():
            opts=st.proposals(defs).get((0,a,b,edges),[])
            hits=[h for h in matches(opts,rec) if marginal(st,*h,rec)>0]
            apply_hits(st,hits,i)
    return states
def schedule(s,N,E,defs,flat_defs,roots):
    anchors={};joints={}
    def expand_ref(sym,tree=None):
        t,i=sym
        if t!='h':
            anchor=s.code(min(tree.nodes) if tree else 0,w.width(N))
            assert anchor not in anchors
            anchors[anchor]=sym
            return [(anchor,j) for j in range(1 if t=='p' else flat_defs[i][0])]
        rec,a,b,seam=defs[i]
        def stitch(left,right,slots):
            for j,(d,l,pa,r,pb,yaw) in enumerate(seam):
                slot=s.code(slots[j] if slots else 0,w.width(E))
                assert slot not in joints
                endpoints=(left[l],pa,right[r],pb)
                if d:endpoints=(right[r],pb,left[l],pa)
                joints[slot]=(*endpoints,struct.unpack('>d',yaw)[0])
        children=tree.children if tree else ();links=tree.seams if tree else ()
        if not rec:
            left=expand_ref(a,children[0] if tree else None)
            right=expand_ref(b,children[1] if tree else None)
            stitch(left,right,links[0] if tree else ())
            return left+right
        count=w.gamma(s,len(children)-1 if tree else 0)+1
        def chain(k):
            if k==1:
                head=expand_ref(a,children[0] if tree else None);return head,head
            prefix,last=chain(k-1)
            nxt=expand_ref(a,children[k-1] if tree else None)
            stitch(last,nxt,links[k-2] if tree else ())
            return prefix+nxt,nxt
        return chain(count)[0]
    num=w.gamma(s,len(roots))
    for j in range(num):
        tree=roots[j] if roots else None
        i=s.code(tree.sym[1] if tree else 0,8)
        expand_ref(('h',i),tree)
    return anchors,joints

# Reuse baseline primitive and rule payloads verbatim. The schedule supplies only
# opcodes, catalog stems/rule references, and links implied by learned productions.
import inspect
code=inspect.getsource(model)
code=code.replace('def model(s,rs,hs,data=None,batch=()):','def hierarchical_model(s,rs,hs,defs,roots=(),data=None,batch=()):')
code=code.replace('    restored_n=', '    scheduled,joints=schedule(s,n,e,defs,rs,roots)\n    resolved={}\n    restored_n=')
code=code.replace('        if not s.code(int(first in by_node),1):',"""        hint=scheduled.get(first)
        is_call=(hint[0]=='r') if hint else s.code(int(first in by_node),1)
        if not is_call:""")
code=code.replace("w.typed(s,'stem',v),w.gamma(s,c)","hint[1] if hint else w.typed(s,'stem',v),w.gamma(s,c)").replace('restored_n[first]=(', 'resolved[first]=[first];restored_n[first]=(')
code=code.replace('r=s.code(r,8);','r=hint[1] if hint else s.code(r,8);').replace('        slots=[','        resolved[first]=ns\n        slots=[')
code=code.replace('    for i in range(e):',"""    for slot,((a,l),pa,(b,r),pb,yaw) in joints.items():
        assert restored_e[slot] is None
        restored_e[slot]=(resolved[a][l],pa,resolved[b][r],pb,0,yaw,False,(0.,0.,0.))
    for i in range(e):""")
exec(code)

def evaluate(dataset,states,defs,expected):
    data,byrow,rs,hs=dataset
    writer=w.Writer();library(writer,rs,hs)
    if defs:
        w.gamma(writer,len(defs))
        for p in defs:production(writer,p)
    library_bits=len(writer.data)
    w.gamma(writer,len(data));stats=Counter();counts=Counter();examples={};touched=set();model_lengths=defaultdict(set)
    def walk(u,row,d):
        if u.sym[0]!='h':return
        i=u.sym[1];counts[i]+=1;touched.add(row)
        stats['max_depth']=max(stats['max_depth'],d);stats['max_bricks']=max(stats['max_bricks'],len(u.nodes))
        model_lengths[i].add(len(u.children))
        old=examples.get(i)
        if old is None or len(u.children)>old['repeats']:
            examples[i]=dict(row=row,nodes=u.nodes,children=[x.nodes for x in u.children],links=u.seams,repeats=len(u.children))
        for x in u.children:walk(x,row,d+1)
    for row,datum in data.items():
        roots=[u for k,u in sorted(states[row].units.items()) if u.sym[0]=='h']
        for u in roots:walk(u,row,1)
        if defs:hierarchical_model(writer,rs,hs,defs,roots,datum,byrow.get(row,[]))
        else:model(writer,rs,hs,datum,byrow.get(row,[]))
    reader=w.Reader(writer.data);lr,lh=library(reader,{},{});decoded=[]
    if defs:decoded=[production(reader) for _ in range(w.gamma(reader))]
    assert decoded==defs and w.gamma(reader)==len(data)
    for row,datum in data.items():
        ns,es=hierarchical_model(reader,lr,lh,decoded) if decoded else model(reader,lr,lh)
        assert ns==datum[0] and len(es)==len(datum[1])
        for a,b in zip(es,datum[1]):
            assert a[:5]==b[:5] and a[6]==b[6] and struct.pack('>dddd',a[5],*a[7])==struct.pack('>dddd',b[5],*b[7])
    assert reader.pos==len(writer.data)
    return dict(total=reader.pos,net=expected['raw']-reader.pos,delta=expected['total']-reader.pos,lib=library_bits,models=len(touched),verified=len(data),counts=counts,examples=examples,stats=stats,lengths={i:sorted(v) for i,v in model_lengths.items()})

def run():
    datasets2=[]
    for split in (0,1):
        with open(f'.cache/lego/hierarchy_{split}.pkl','rb') as f:datasets2.append(pickle.load(f))
    prior=json.loads((baseline/'metrics.json').read_text());report={}
    for mode in ('single','nested','recursive'):
        defs,states,gains=train(*datasets2[0][:2],mode)
        metrics=evaluate(datasets2[0],states,defs,prior['0_all'])
        assert sum(gains)==metrics['delta'],(sum(gains),metrics['delta'])
        held=evaluate(datasets2[1],transfer(*datasets2[1][:2],defs),defs,prior['1_all'])
        report[mode]=dict(definitions=defs,train=metrics,heldout=held,gains=gains)
        print(mode,len(defs),metrics['delta'],held['delta'],held['net'],held['stats'],[i for i,p in enumerate(defs) if p[0]],flush=True)
        (here/'results.json').write_text(json.dumps(report,default=lambda x:x.hex() if isinstance(x,bytes) else int(x),indent=2))
if __name__=='__main__':run()
