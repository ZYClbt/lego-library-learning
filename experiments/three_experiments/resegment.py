"""Replace up to two overlapping original flat calls with an exact higher-level join."""
from common import *
from collections import defaultdict,Counter
import struct
class SearchState(h.State):
    def __init__(self,datum,batch):
        super().__init__(datum,batch)
        self.stems=[s for s,c in datum[0]]
        self.flat={min(o.nodes):item for item in batch for o in [item[3]]}
        self.dropped=set()
    def alternatives(self,defs,permit):
        # A negative virtual key identifies a primitive exposed by opening a flat call.
        owner={node:(anchor,i) for anchor,u in self.units.items() for i,node in enumerate(u.nodes)}
        def choices(node):
            k,j=owner[node]
            yield k,j
            if permit and self.units[k].sym[0]=='r':yield -node-1,0
        pairs=defaultdict(list)
        for slot,(n,pa,m,pb,kind,y,flip,rot) in enumerate(self.edges):
            for x,l in choices(n):
                for z,r in choices(m):
                    if x==z:continue
                    ox=owner[n][0];oz=owner[m][0]
                    if ox==oz and max(x,z)>=0:continue
                    if ox!=oz and slot not in self.available:continue
                    if ox==oz and slot not in self.available and ox not in self.flat:continue
                    d=0 if x<z else 1
                    k=(x,z) if not d else (z,x)
                    item=(d,l,pa,r,pb,struct.pack('>d',y)) if not d else (d,r,pb,l,pa,struct.pack('>d',y))
                    pairs[k].append(None if kind or flip or struct.pack('>ddd',*rot)!=bytes(24) else (item,slot))
        def unit(k):
            if k>=0:return self.units[k]
            node=-k-1;return h.Unit(('p',self.stems[node]),(node,))
        result=defaultdict(list)
        for (x,z),es in pairs.items():
            if None in es:continue
            u,v=unit(x),unit(z)
            removed=tuple(sorted({owner[-i-1][0] for i in (x,z) if i<0}))
            # Canonical orientation uses the real graph positions, independent of virtual IDs.
            es.sort();back=sorted(((1-d,r,pb,l,pa,y),s) for (d,l,pa,r,pb,y),s in es)
            if (v.sym,u.sym,back)<(u.sym,v.sym,es):u,v,es=v,u,back
            path=(min(u.nodes),min(v.nodes));slots=tuple(s for _,s in es)
            key=(0,u.sym,v.sym,tuple(f for f,s in es))
            gain=h.leaf_credit(self,u)+h.leaf_credit(self,v)-8+sum(self.edgecost[s]-h.w.width(self.E) for s in slots)
            gain-=sum(self.flat[k][0] for k in removed)
            if gain<=0:continue
            conflicts=set(u.nodes+v.nodes)
            for k in removed:conflicts.update(self.flat[k][3].nodes)
            rootdelta=1-sum(unit.sym[0]=='h' for unit in (u,v))
            result[key].append((path,slots,removed,conflicts,gain,rootdelta))
        return result
    def apply(self,hits,i):
        for path,slots,removed,_,_,_ in hits:
            for k in removed:
                u=self.units.pop(k);o=self.flat[k][3]
                for node in u.nodes:self.units[node]=h.Unit(('p',self.stems[node]),(node,))
                self.available.update(s-self.N for s in o.slots[len(o.nodes):])
                self.dropped.add(k)
            h.apply_hits(self,[(path,(slots,))],i)
def ordered_hits(options):
    seen=set();result=[]
    for hit in sorted(options,key=lambda v:(v[0],v[1],v[2])):
        if seen.isdisjoint(hit[3]):
            result.append(hit);seen.update(hit[3])
    return result
def fit_or_apply(dataset,permit,frozen=None):
    data,batch,rs,hs=dataset
    states={r:SearchState(d,batch.get(r,[])) for r,d in data.items()};defs=[];gainlog=[]
    for i in range(32 if frozen is None else len(frozen)):
        candidates=defaultdict(dict)
        for row,st in states.items():
            opts=st.alternatives(defs,permit)
            if frozen is not None:opts={frozen[i]:opts.get(frozen[i],[])}
            for key,items in opts.items():
                if items:candidates[key][row]=ordered_hits(items)
        if frozen is not None:key=frozen[i]
        else:
            best=0;key=None
            for p,across in candidates.items():
                if len(across)<2:continue
                val=-h.length(h.production,p)-h.w.bits(i+1)+(h.w.bits(i) if i else -len(states))
                for row,hits in across.items():
                    st=states[row];val+=sum(hit[4] for hit in hits)
                    val-=h.w.bits(st.roots+sum(hit[5] for hit in hits))-h.w.bits(st.roots)
                if val>best or (val==best and key and p<key):best=val;key=p
            if key is None:break
            gainlog.append(best)
        defs.append(key)
        for row,hits in candidates.get(key,{}).items():states[row].apply(hits,i)
    kept={r:[v for v in items if min(v[3].nodes) not in states[r].dropped] for r,items in batch.items()}
    return defs,states,(data,kept,rs,hs),gainlog

def run_resegmentation_comparison():
    sets=datasets();res={}
    for permit in (False,True):
        defs,states,d,g=fit_or_apply(sets[0],permit)
        tm=check(0,d,states,defs);assert tm['delta']==sum(g),(tm['delta'],sum(g))
        dropped_train=sum(len(st.dropped) for st in states.values())
        _,vs,vd,_=fit_or_apply(sets[1],permit,defs);val=check(1,vd,vs,defs)
        res[str(permit)]=dict(definitions=defs,train=tm,heldout=val,dropped_train=dropped_train,dropped_heldout=sum(len(st.dropped) for st in vs.values()))
        print(permit,len(defs),tm['delta'],val['delta'],dropped_train,res[str(permit)]['dropped_heldout'],flush=True)
        dump('resegment.json',res)

if __name__ == "__main__":
    run_resegmentation_comparison()
