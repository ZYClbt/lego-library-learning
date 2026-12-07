from common import *
import layout as lay
import resegment as seg

def decode(defs):
    return [(mode,tuple(a),tuple(b),tuple(tuple(f[:-1])+(bytes.fromhex(f[-1]),) for f in seam)) for mode,a,b,seam in defs]
with open('.cache/lego/fresh.pkl','rb') as fp:fresh=pickle.load(fp)
pr=json.loads((root/'fresh_flat.json').read_text())['metrics']
res={'flat':pr}
exact=json.loads((root/'resegment.json').read_text())
cv=json.loads((root/'cv_defs.json').read_text())
for name,ds in [('exact_train_gain',exact['False']['definitions']),*cv.items()]:
    defs=decode(ds);res[name]=h.evaluate(fresh,h.transfer(*fresh[:2],defs),defs,pr)
ds=decode(exact['True']['definitions']);_,vs,vd,_=seg.fit_or_apply(fresh,True,ds)
res['resegment']=h.evaluate(vd,vs,ds,pr);res['resegment']['dropped']=sum(len(s.dropped) for s in vs.values())
sets=datasets();records=json.loads((root/'layout.json').read_text());detail={}
for family in (0,1,2):
    lay.family=family;c=lay.c
    defs=decode(records[str(family)]['defs'])
    policies={'layout_'+str(family):defs}
    if family==2:
        pairs,_,_=c.learn(*sets[0][:2],[0]);policies['layout_pairs_only']=pairs
    for name,defs in policies.items():
        for label,d,base in [('fresh',fresh,pr),('heldout',sets[1],prior['1_all'])]:
            vs=c.initial(*d[:2]);options=c.options(vs)
            for i,key in enumerate(defs):
                for row,hits in c.available_hits(vs,options,key).items():c.apply_hits(vs[row],hits,i)
            stats={'transmitted':0,'referenced':0}
            def trace(s,known,layout=()):
                if isinstance(s,c.w.Writer):stats['referenced' if layout in known else 'transmitted']+=1
                return lay.layout_arg(s,known,layout)
            c.layout_arg=trace
            m=c.evaluate(d,vs,defs,base);c.layout_arg=lay.layout_arg
            m['layout_arguments']=stats
            if name=='layout_2':
                c.layout_arg=lambda stream,known,layout=():lay.contact_layout(stream,layout)
                full=c.evaluate(d,vs,defs,base)
                c.layout_arg=lay.layout_arg
                m['reference_savings_at_fixed_calls']=m['net']-full['net']
                m['always_transmit_verified']=full['verified']
            if label=='fresh':res[name]=m
            else:detail[name]=m
            print(name,label,m['delta'],stats,flush=True)
dump('fresh_results.json',res);dump('layout_audit.json',detail)
