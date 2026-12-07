"""Marginal effect of semantic end-pair calls in the frozen held-out library."""
from pathlib import Path
source=Path(__file__).with_name('run.py')
exec(compile(source.read_text().split('experiment={}')[0],str(source),'exec'))
policy=json.loads((out/'frozen.json').read_text())
pool=list(map(nested,policy['patterns']));target_id=policy['target_id']
rs=set(policy['policies']['all']['rules']);hs=set(policy['policies']['all']['helpers'])
train,test=datasets('large')
groups,_=load_records(train,rows[0],stems);base=propose(groups);defs=[fields(r) for r in base]
data={row:graph_fields(g) for row,g in zip(rows[1],test,strict=True)}
groups,_=load_records(test,rows[1],stems);opts=matching(groups)
rr=records([v if i in rs else [] for i,v in enumerate(opts)],data)
@lru_cache(None)
def geometry_test(stem,end,ids,peers,h):
    slope=pool[h][0]
    if not isinstance(slope[0],tuple):return False
    grid=spatial.grid(stem,end);xyz=np.array(list(grid.values()));pts=np.array([grid[x] for x in ids])
    for axis in (0,2):
        coord=pts[:,axis];lo,hi=xyz[:,axis].min(),xyz[:,axis].max()
        if hi<=lo or hi-lo<np.ptp(xyz[:,2-axis]) or min(coord)!=lo or max(coord)!=hi:continue
        if not all(slope[j][axis]==-1 for j in range(len(ids)) if coord[j]==lo):continue
        if not all(slope[j][axis]==1 for j in range(len(ids)) if coord[j]==hi):continue
        u,v=sorted(set(peers))
        a=coord[np.array(peers)==u];b=coord[np.array(peers)==v]
        if max(a)<min(b) or max(b)<min(a):return True
    return False
def marked(r,ch,o):
    if not ch:return []
    result=[];choice=dict(ch)
    for k,stem,ids,peers,cols in blocks(base[r],o):
        if k not in choice or len(set(peers))!=2:continue
        u,v=sorted(set(peers))
        if base[r].exprs[u]!=base[r].exprs[v]:continue
        if geometry_test(stem,k%2,ids,peers,choice[k]):
            result.append(dict(rule=base[r].name,model=o.row,base=stem,children=ast.literal_eval(o.values[u]),nodes=o.nodes,role=k,ports=ids,helper=choice[k]))
    return result
full=pack(rr,rs,hs)
examples=[ex for _,r,ch,o in full for ex in marked(r,ch,o)]
filt=[h for h in rr if not marked(*h[1:])]
report=dict(semantic_calls=len(examples),models=len({e['model'] for e in examples}),by_rule=dict(Counter(e['rule'] for e in examples)),examples=examples,without_semantic=measure(data,filt,rs,hs),without_helper=measure(data,rr,rs,hs-{target_id}),helper_def_bits=5+length(w.pattern,pool[target_id]))
(out/'ablation.json').write_text(json.dumps(report,indent=2))
print({k:v for k,v in report.items() if k!='examples'})
