"""Post hoc audit of a precisely defined two-ended, same-child motif."""
from pathlib import Path
source=Path(__file__).with_name('elastic.py')
exec(compile(source.read_text().split('train,test=datasets')[0],str(source),'exec'))
graphs=datasets('large');support=defaultdict(dict);found={};held_models=defaultdict(set)
for split,(items,ids) in enumerate(zip(graphs,rows)):
    groups,_=load_records(items,ids,stems)
    if split==0:base=propose(groups)
    paired=[r for r in base if r.topology[0]==3 and len(set(r.exprs[:3]))==2]
    for r in paired:
        for _,_,o in offers([r],groups)[r.name]:
            for k,stem,ports,peers,omitted in blocks(r,o):
                both=sorted(set(peers))
                if len(both)!=2 or r.exprs[both[0]]!=r.exprs[both[1]]:continue
                grid=spatial.grid(stem,k%2)
                if not all(x in grid for x in ports):continue
                xyz=np.array(list(grid.values()));coords=np.array([grid[x] for x in ports])
                for axis in (0,2):
                    width=xyz[:,axis].ptp()
                    if width<=0 or width<xyz[:,2-axis].ptp():continue
                    groups2=[coords[np.array(peers)==peer,axis] for peer in both]
                    lower,upper=sorted(groups2,key=lambda a:a.min())
                    gap=upper.min()-lower.max()
                    if gap<=0 or lower.min()!=xyz[:,axis].min() or upper.max()!=xyz[:,axis].max():continue
                    example=dict(model=o.row,rule=r.name,nodes=o.nodes,parts=[ast.literal_eval(o.values[n]) for n in range(3)],owner=k//2,end=k%2,ids=ports,peers=peers,axis=axis,span=width,gap=gap,grid={i:list(v) for i,v in grid.items()})
                    original=r.offer(o)[1]
                    args=[str(int(r.name[1:])),repr({k:0}),*[repr("p"+str(n)) for n in o.nodes],*[o.values[c] for c in r.cols if c not in omitted]]
                    hypothetical="S("+", ".join(args)+f", slots={o.slots!r})"
                    example["call_bytes_change"]=chars(hypothetical)-chars(original)
                    for p in projected(stem,k%2,ports):
                        if len(set(s[axis] for s in p[0]))<2:continue
                        key=(r.name,k,p)
                        if split and key not in eligible:continue
                        if spatial.ports(stem,k%2,p)!=ports:continue
                        if split:found.setdefault(key,example);held_models[key].add(o.row)
                        else:support[key].setdefault((o.row,width,gap),example)
    if not split:
        eligible={k:v for k,v in support.items() if len({row for row,w,g in v})>=2 and len({gap for row,w,gap in v})>=2}
        print('training probe',len(eligible),flush=True)
if found:
    key=max(found,key=lambda k:(len({row for row,_,_ in eligible[k]}),len({w for _,w,g in eligible[k]}),-len(repr(k)),repr(k)))
    test=found[key];training=list(eligible[key].values());tr=max(training,key=lambda e:abs(e['gap']-test['gap']))
    result=dict(heldout_models=len(held_models[key]),rule=key[0],pattern=key[2],models=len({e['model'] for e in training}),train=tr,heldout=test)
else:result={}
(folder/'target_probe.json').write_text(json.dumps(result,indent=2))
print('heldout probe',len(found),flush=True)
