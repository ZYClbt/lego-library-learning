"""Same candidates and search policy, with the previous Python source-length objective."""
from pathlib import Path
source=Path(__file__).with_name('run.py')
exec(compile(source.read_text().split('experiment={}')[0],str(source),'exec'))
frozen=json.loads((out/'frozen.json').read_text());pool=list(map(nested,frozen['patterns']));target_id=frozen['target_id']
train,test=datasets('large');groups,_=load_records(train,rows[0],stems);base=propose(groups);defs=[fields(r) for r in base]
old=json.loads((previous/'frozen.json').read_text())
start_rs={i for i,r in enumerate(base) if r.name in old['rules']};start_hs={pool.index(p) for p in frozen_patterns(previous/'frozen.json')}
def text_records(options):
    rows_out=[]
    for r,occ in enumerate(options):
        for o in occ:
            rule=base[r];gain,call,_=rule.offer(o)
            if gain>0:rows_out.append((gain,r,(),o))
            bs=[(k,i,cols) for k,st,ids,peers,cols in blocks(rule,o) for i in helpers(st,k%2,ids)]
            for combo in itertools.chain(((x,) for x in bs),itertools.combinations(bs,2)):
                ch=dict(sorted((k,i) for k,i,c in combo))
                if len(ch)!=len(combo):continue
                omitted=set.union(*(x[2] for x in combo))
                args=[str(r),repr(ch),*[repr('p'+str(i)) for i in o.nodes],*[o.values[c] for c in rule.cols if c not in omitted]]
                cost=chars('S('+', '.join(args)+f', slots={o.slots!r})')
                if o.gross-cost>max(0,gain):rows_out.append((o.gross-cost,r,tuple(ch.items()),o))
    return sorted(rows_out,key=lambda x:(-x[0],x[1],x[2],x[3].row,x[3].slots))
opts=matching(groups);rr=text_records(opts)
ids={v:i for i,v in enumerate(rows[0])}
cost0=len((decoder+'functions = {\n}\n').encode())
costs=[len(r.body.encode()) for r in base]+[len(definition(i,p).encode()) for i,p in enumerate(pool)]
suffix=[' '.join(map(str,(r,sum(1<<i for i in {i for _,i in ch}),g,ids[o.row],len(o.nodes),*o.nodes))) for g,r,ch,o in rr]
def train_select(rs,hs):
    active=rs|{len(base)+i for i in hs}
    lines=[f'{len(base)} {len(pool)} {len(ids)} {len(rr)} {cost0}',*[f'{c} {int(i in active)}' for i,c in enumerate(costs)],*suffix]
    sc,*idx=map(int,subprocess.run([os.environ['TEXT_SELECTOR']],input='\n'.join(lines),text=True,capture_output=True,check=True).stdout.split())
    return sc,{i for i in idx if i<len(base)},{i-len(base) for i in idx if i>=len(base)}
sc,rs,hs=max([train_select(start_rs,start_hs),train_select(set(range(len(base))),set(range(len(pool))))],key=lambda x:x[0])
train_count=sum(target_call(r,ch) for g,r,ch,o in pack(rr,rs,hs))
groups,_=load_records(test,rows[1],stems);opts=matching(groups)
active=[v if i in rs else [] for i,v in enumerate(opts)];calls=pack(text_records(active),rs,hs)
data={row:graph_fields(g) for row,g in zip(rows[1],test)}
report=dict(train_bytes_net=sc,train_target=train_count,heldout_target=sum(target_call(r,ch) for g,r,ch,o in calls),heldout_bytes_net=sum(g for g,*_ in calls)-sum(costs[r] for r in rs)-sum(costs[len(base)+i] for i in hs)-(cost0 if hs else 0),dsl=measure(data,records(active,data),rs,hs))
(out/'matched_text.json').write_text(json.dumps(report,indent=2));print(report)
