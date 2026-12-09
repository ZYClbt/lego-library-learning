"""Trace the actual consuming calls on pre-nominated interfaces of new designs."""
import json
import os
import sys
import hashlib
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE,'../whole_graph_pilot'))
from evaluate import (BitCount, body, c, choose_calls, choose_overlay, dataset, exact, fit_dictionary, header,
                      inspect_graph, program_blob, read_json, root_calls, upper_definitions, w)
from matched import graph_codec, measure
from cohorts import graphs, split_rows
from component_subset import arrays, get_graph
from streams import STEMS


def build_calls(selected, ids, rs, hs):
    records,_=c.load_records(selected,ids,c.stems)
    data={row:w.graph_fields(g) for row,g in zip(ids,selected,strict=True)}
    options=c.matching(records)
    offers=c.records([items if i in rs else [] for i,items in enumerate(options)],data)
    packed=defaultdict(list)
    for item in c.pack(offers,set(rs),set(hs)):
        packed[item[3].row].append(item)
    return data,packed


def trace(graph,plan,overlay):
    n=len(graph[0])
    events=[]
    for _,rule,_,occ in plan[0]:
        events.append(dict(method='local',rule=rule,nodes=list(occ.nodes),slots=[i-n for i in occ.slots[len(occ.nodes):]]))
    for root in plan[1]:
        events.append(dict(method='composition',rule=root.sym[1],nodes=list(root.nodes),
                           slots=[i for seam in root.seams for i in seam]))
    for item in overlay:
        events.append(dict(method='copy',rule=item.rule,nodes=list(item.target),reference=list(item.source),
                           slots=[i for group in item.slots for i in group]))
    return events


def without_target(graph, plan, overlay, slots):
    """Hold all other emitted instructions fixed; remove dependent composition calls."""
    local,roots=plan
    n=len(graph[0])
    retained=[]
    removed_nodes=set()
    for item in local:
        occ=item[3]
        if any(i-n in slots for i in occ.slots[len(occ.nodes):]):
            removed_nodes.update(occ.nodes)
        else:
            retained.append(item)
    roots=[r for r in roots if removed_nodes.isdisjoint(r.nodes) and
           all(slots.isdisjoint(seam) for seam in r.seams)]
    remaining=[item for item in overlay if all(slots.isdisjoint(group) for group in item.slots)]
    return (retained,roots),remaining


def evaluate_arm(name, entries, full, dictionary, base, proposals):
    by_row=defaultdict(list)
    for kind,entry in entries:
        by_row[entry['row']].append((kind,entry))
    ids=list(by_row)
    rules,helpers,defs=base
    data,packed=build_calls([get_graph(full,r) for r in ids],ids,rules,helpers)
    roots=root_calls(data,packed,defs)
    program=program_blob(proposals)
    writer=w.Writer()
    header(writer,dictionary,*base,program)
    w.gamma(writer,len(data))
    observations=[]
    plans={}
    body_sizes={}
    for row,g in data.items():
        plan=choose_calls(g,dictionary,*base,packed.get(row,()),roots[row])
        plans[row]=plan
        offers,_=inspect_graph(g,proposals)
        overlay=choose_overlay(g,dictionary,proposals,base,plan,offers)
        before=len(writer.data)
        body(writer,dictionary,base,proposals,g,plan,overlay)
        body_sizes[row]=len(writer.data)-before
        events=trace(g,plan,overlay)
        for kind,target in by_row[row]:
            slots=set(target['slots'])
            used=[e for e in events if slots.intersection(e['slots'])]
            covered=sorted(slots.intersection(i for e in used for i in e['slots']))
            disabled_plan,disabled_overlay=without_target(g,plan,overlay,slots)
            alternative=w.Writer()
            body(alternative,dictionary,base,proposals,g,disabled_plan,disabled_overlay)
            reader=w.Reader(alternative.data)
            assert exact(body(reader,dictionary,base,proposals))==exact(g) and reader.pos==len(alternative.data)
            assert all(slots.isdisjoint(event['slots']) for event in trace(g,disabled_plan,disabled_overlay))
            observations.append(dict(target_removal_bits=len(alternative.data)-body_sizes[row],kind=kind,**target,type_names=[STEMS[i] for i in target['types']],
                                     covered=covered,full_coverage=len(covered)==len(slots),calls=used,
                                     core_hit=any(e['method']!='copy' for e in used),
                                     ports=[[g[1][i][1],g[1][i][3]] for i in target['slots']]))
    ordinary=measure(data,dictionary,{}, {},[],{})
    core=measure(data,dictionary,rules,helpers,defs,plans)
    # (ceil(B/8),) uint8 - the fully charged, padded held-out stream.
    packed_bytes=np.packbits(np.frombuffer(writer.data,dtype=np.uint8)).tobytes()
    reader=w.Reader(np.unpackbits(np.frombuffer(packed_bytes,dtype=np.uint8)).tobytes())
    table,read_base,blob=header(reader,None,{}, {},[],b'')
    assert blob==program and w.gamma(reader)==len(data)
    import zlib
    read_specs=json.loads(zlib.decompress(blob))['specs']
    for g in data.values():
        assert exact(body(reader,table,read_base,read_specs))==exact(g)
    assert reader.pos==len(writer.data)
    return dict(verified=len(data),ordinary=ordinary['total_bits'],core=core['total_bits'],complete=reader.pos,
                sha256=hashlib.sha256(packed_bytes).hexdigest(), rows=[
                    dict(row=row,ordinary=ordinary['by_row'][row],core=core['by_row'][row],complete=body_sizes[row])
                    for row in ids],targets=observations)


def main():
    manifest=read_json(os.path.join(HERE,'split.json'))
    full=arrays('sft')
    train,_,rs,hs=dataset('train')
    frozen=read_json('experiments/dsl_bits/frozen.json')
    c.pool=list(map(c.nested,frozen['patterns']))
    c.target_id=frozen['target_id']
    groups,_=c.load_records(graphs('train'),split_rows()['train'],c.stems)
    c.base=c.propose(groups)
    c.defs=[c.fields(rule) for rule in c.base]
    assert all(c.defs[i]==r for i,r in rs.items())
    base=rs,hs,upper_definitions()
    dictionary=fit_dictionary(train.values())
    proposals=[p for p in read_json('experiments/whole_graph_pilot/proposals.json') if p['operation']=='copy_path']
    arms={k:[(k,p[k]) for p in manifest['pairs']] for k in ('novel','familiar')}
    arms['within']=[(k,p[k]) for p in manifest['within'] for k in ('novel','familiar')]
    result={}
    for name,entries in arms.items():
        result[name]=evaluate_arm(name,entries,full,dictionary,base,proposals)
        print(name,{k:v for k,v in result[name].items() if k not in ('rows','targets')},flush=True)
    with open(os.path.join(HERE,'metrics.json'),'w') as f:
        json.dump(result,f,indent=2)
        f.write('\n')

if __name__=='__main__':
    main()
