"""Score both frozen proposer outputs using exactly the same binary codec."""
import hashlib
import inspect
import json
import os
import sys
import zlib
from collections import Counter

import numpy as np

from language import HERE
from freeze import design, save
from match import as_matches, definition, offers_for
from evaluate import (BitCount, c, choose_calls, dataset, exact, fit_dictionary, graph_codec, header, read_json,
                      root_calls, upper_definitions, w)
from codec import Instruction, wire
from ordinary import contact_payload
from patterns import attributes


def links(spec, positions):
    return tuple((positions[a],positions[b]) for a,b in spec['topology'])


def fill_deferred(graph, calls, specs):
    nodes,edges=graph
    references={}
    for call in calls:
        if call.source:
            for a,b in links(specs[call.rule],call.source):
                if (a,b) not in references:
                    references[a,b]=sorted((e for e in edges if e and (e[0],e[2])==(a,b)),
                                            key=lambda e:(e[1],e[3],attributes(e)))
    for call in calls:
        spec=specs[call.rule]
        for j,flag in enumerate(call.skip):
            if flag:
                assert nodes[call.target[j]]==()
                nodes[call.target[j]]=nodes[call.source[j]]
        for j,((a,b),slots) in enumerate(zip(links(spec,call.target),call.slots,strict=True)):
            if call.source:
                original=references[links(spec,call.source)[j]]
                assert len(original)==len(slots)
            for offset,i in enumerate(slots):
                if call.source:
                    _,p,_,q,*params=original[offset]
                    value=(a,p,b,q,*params)
                else:
                    p,q,yaw=call.start
                    left_step,right_step=spec['steps']
                    value=(a,p+offset*left_step,b,q+offset*right_step,0,yaw,False,(0.,)*3)
                assert edges[i]==()
                edges[i]=value
    return graph


def graph_body(stream, dictionary, base, specs, graph=None, plan=((),()), calls=()):
    if not stream.code(int(bool(calls)),1):
        return graph_codec(stream,dictionary,*base,graph,*plan)
    n=w.gamma(stream,len(graph[0]) if graph else 0)
    e=w.gamma(stream,len(graph[1]) if graph else 0)
    count=w.gamma(stream,len(calls))
    instructions=[wire(stream,dictionary,specs,n,e,calls[i] if calls else None) for i in range(count)]
    nodes=[node for item in instructions for node,flag in zip(item.target,item.skip) if flag]
    slots=[i for item in instructions for group in item.slots for i in group]
    result=graph_codec(stream,dictionary,*base,graph,*plan,deferred_nodes=nodes,deferred_edges=slots)
    return fill_deferred(result,instructions,specs)


def prepare_program(specs):
    decoder='\n'.join(inspect.getsource(f) for f in (Instruction,attributes,wire,links,fill_deferred,graph_body))
    return zlib.compress(json.dumps(dict(specs=specs,decoder=decoder),separators=(',',':')).encode(),9)


def pack(graph, dictionary, base, specs, plan, offers):
    nodes,edges=graph
    local,roots=plan
    reserved_nodes={i for _,_,_,o in local for i in o.nodes}|{i for root in roots for i in root.nodes}
    reserved_slots={i-len(nodes) for _,_,_,o in local for i in o.slots[len(o.nodes):]}
    reserved_slots.update(i for root in roots for seam in root.seams for i in seam)
    ranked=[]
    for offer in offers:
        slots={i for group in offer.slots for i in group}
        if slots & reserved_slots:
            continue
        skip=tuple(i not in reserved_nodes for i in offer.target) if offer.source else ()
        edge=edges[offer.slots[0][0]]
        start=() if offer.source else (edge[1],edge[3],edge[5])
        item=Instruction(offer.rule,offer.source,offer.target,skip,offer.slots,start)
        counter=BitCount()
        wire(counter,dictionary,specs,len(nodes),len(edges),item)
        call_length=counter.size
        counter=BitCount()
        for j,flag in enumerate(skip):
            if flag:
                part,color=nodes[item.target[j]]
                dictionary.field(counter,'stem',part)
                dictionary.field(counter,'color',color)
        for i in slots:
            contact_payload(counter,dictionary,edges[i][0],edges[i][2],edges[i])
        gain=counter.size+len(item.slots)*2*w.width(len(nodes))-call_length
        if gain>0:
            ranked.append((gain,item,slots))
    reference_pairs,target_pairs,skipped_nodes,source_nodes=set(),set(),set(),set()
    selected=[]
    for _,item,slots in sorted(ranked,key=lambda x:-x[0]):
        spec=specs[item.rule]
        rp=set(links(spec,item.source)) if item.source else set()
        tp=set(links(spec,item.target))
        skipped={i for i,flag in zip(item.target,item.skip) if flag}
        if (slots & reserved_slots or rp & target_pairs or tp & reference_pairs or
            skipped & (source_nodes|skipped_nodes) or set(item.source) & skipped_nodes):
            continue
        selected.append(item)
        reference_pairs.update(rp)
        target_pairs.update(tp)
        reserved_slots.update(slots)
        skipped_nodes.update(skipped)
        source_nodes.update(item.source)
    def cost(items):
        counter=BitCount()
        graph_body(counter,dictionary,base,specs,graph,plan,items)
        return counter.size
    return selected if selected and cost(selected)<cost(()) else []


def measure(names, data, plans, offers, dictionary, base, baseline):
    if not names:
        # The empty extension is exactly the already decoded baseline stream.
        return dict(total=baseline['total_bits'], net=0, verified=baseline['verified'], calls={},
                    graph_support={}, supplement_bits=0, sha256=baseline['packed_sha256'],
                    by_row={row:0 for row in data})
    specs=[definition(name) for name in names]
    program=prepare_program(specs)
    writer=w.Writer()
    header(writer,dictionary,*base,program)
    w.gamma(writer,len(data))
    usage=Counter()
    support=Counter()
    by_row={}
    for row,g in data.items():
        chosen=pack(g,dictionary,base,specs,plans[row],as_matches(names,offers[row]))
        usage.update(names[x.rule] for x in chosen)
        support.update({names[x.rule] for x in chosen})
        before=len(writer.data)
        graph_body(writer,dictionary,base,specs,g,plans[row],chosen)
        by_row[row]=baseline['by_row'][str(row)]-(len(writer.data)-before)
    # (ceil(B/8),) uint8 - the complete compressed program + ordered graph stream.
    payload=np.packbits(np.frombuffer(writer.data,dtype=np.uint8)).tobytes()
    reader=w.Reader(np.unpackbits(np.frombuffer(payload,dtype=np.uint8)).tobytes())
    table,decoded_base,blob=header(reader,None,{}, {},[],b'')
    assert blob==program and w.gamma(reader)==len(data)
    decoded_specs=json.loads(zlib.decompress(blob))['specs']
    for g in data.values():
        assert exact(graph_body(reader,table,decoded_base,decoded_specs))==exact(g)
    assert reader.pos==len(writer.data)
    supplement_bits=w.bits(len(program))+8*len(program)
    net=baseline['total_bits']-reader.pos
    assert sum(by_row.values())-supplement_bits==net
    return dict(total=reader.pos,net=net,verified=len(data),calls={r:usage[r] for r in names},
                graph_support={r:support[r] for r in names}, supplement_bits=supplement_bits,
                sha256=hashlib.sha256(payload).hexdigest(),by_row=by_row)


def main(methods):
    from matched import measure as measure_core
    from cohorts import graphs, split_rows
    from component_subset import arrays, get_graph
    sys.path.insert(0,os.path.join(HERE,'../novel_pairs'))
    from evaluate_transfer import build_calls

    manifest, digest = design()
    libraries = {m:read_json(os.path.join(HERE,m+'.json')) for m in methods}
    assert all(lib['design_sha256']==digest for lib in libraries.values())
    union = sorted({r for lib in libraries.values() for r in lib['frozen']})
    train,_,rules,helpers = dataset('train')
    dictionary = fit_dictionary(train.values())
    frozen = read_json('experiments/dsl_bits/frozen.json')
    c.pool = list(map(c.nested,frozen['patterns']))
    c.target_id = frozen['target_id']
    records,_ = c.load_records(graphs('train'),split_rows()['train'],c.stems)
    c.base = c.propose(records)
    c.defs = [c.fields(r) for r in c.base]
    assert all(c.defs[i]==rule for i,rule in rules.items())
    base = rules,helpers,upper_definitions()
    full = arrays('sft')
    historical = read_json('experiments/compression_controls/matched.json')
    output = {m:{} for m in methods}
    for cohort, ids in manifest['cohorts'].items():
        if cohort in historical:
            data,calls,_,_ = dataset(cohort)
        else:
            data,calls = build_calls([get_graph(full,row) for row in ids],ids,rules,helpers)
        assert list(data)==ids
        roots = root_calls(data,calls,base[2])
        plans = {r:choose_calls(g,dictionary,*base,calls.get(r,()),roots[r]) for r,g in data.items()}
        baseline = measure_core(data,dictionary,*base,plans)
        if cohort in historical:
            assert baseline['packed_sha256']==historical[cohort]['learned']['packed_sha256']
        baseline['by_row'] = {str(r):v for r,v in baseline['by_row'].items()}
        offers = {r:offers_for(g,union) for r,g in data.items()}
        for method,lib in libraries.items():
            result = dict(baseline_bits=baseline['total_bits'],baseline_sha256=baseline['packed_sha256'])
            for family in ('COPY','RUN','all'):
                names = [r for r in lib['frozen'] if family=='all' or r.startswith(family+'/')]
                result[family] = measure(names,data,plans,offers,dictionary,base,baseline)
            output[method][cohort] = result
            print(method,cohort,result['COPY']['net'],result['all']['net'],flush=True)
    for method,result in output.items():
        save(os.path.join(HERE,method+'_scores.json'),result)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('methods',nargs='+',choices=('qwen27','gemma27','program_search'))
    main(p.parse_args().methods)
