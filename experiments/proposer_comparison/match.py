"""Exact matching for the shared language of directed constructions and port runs."""
import os
import sys
from collections import defaultdict
from itertools import product

from language import HERE, RULES, SHAPES
sys.path.insert(0, os.path.join(HERE,'../whole_graph_pilot'))
from patterns import Match, attributes


def definition(rule: str) -> dict:
    params=RULES[rule]
    if rule.startswith('RUN/'):
        a,b,m=params
        return dict(operation='port_run', topology=[[0,1]], min_contacts=m, steps=[a,b])
    shape,m=params
    return dict(operation='copy_path', topology=[list(e) for e in SHAPES[shape]], links=len(SHAPES[shape]), minimum=m)


def embeddings(topology, groups, outgoing, incoming):
    """Enumerate labeled-role injective embeddings in canonical node order."""
    roles=[None]*(len(topology)+1)

    def visit(index):
        if index==len(topology):
            yield tuple(roles)
            return
        left,right=topology[index]
        a,b=roles[left],roles[right]
        if a is not None:
            options=((a,j) for j in outgoing.get(a,()))
        elif b is not None:
            options=((j,b) for j in incoming.get(b,()))
        else:
            options=groups
        for x,y in options:
            if (a is not None and x!=a) or (b is not None and y!=b):
                continue
            if (a is None and x in roles) or (b is None and y in roles):
                continue
            roles[left],roles[right]=x,y
            yield from visit(index+1)
            roles[left],roles[right]=a,b
    return visit(0)


def offers_for(graph, names):
    nodes,edges=graph
    pairs=defaultdict(list)
    for i,(a,_,b,*_) in enumerate(edges):
        pairs[a,b].append(i)
    groups={key:tuple(sorted(slots,key=lambda i:(edges[i][1],edges[i][3],attributes(edges[i]),i)))
            for key,slots in sorted(pairs.items()) if key[0]!=key[1] and key[::-1] not in pairs
            and all(edges[i][4]==0 for i in slots)}
    signatures={pair:tuple((edges[i][1],edges[i][3],attributes(edges[i])) for i in slots) for pair,slots in groups.items()}
    outgoing,incoming=defaultdict(list),defaultdict(list)
    for a,b in groups:
        outgoing[a].append(b)
        incoming[b].append(a)
    matches={}
    for name in names:
        spec=definition(name)
        hits=[]
        if spec['operation']=='port_run':
            a,b=spec['steps']
            for pair,slots in groups.items():
                p,q,attr=signatures[pair][0]
                if (len(slots)>=spec['min_contacts'] and not attr[2] and attr[3]==bytes(24)
                    and all(val==(p+j*a,q+j*b,attr) for j,val in enumerate(signatures[pair]))):
                    hits.append(((),pair,(slots,)))
        else:
            topo=spec['topology']
            seen=defaultdict(list)
            duplicate_targets=set()
            for path in embeddings(topo,groups,outgoing,incoming):
                pairs_in_path=tuple((path[a],path[b]) for a,b in topo)
                slots=tuple(groups[p] for p in pairs_in_path)
                if min(map(len,slots))<spec['minimum']:
                    continue
                key=tuple(nodes[i] for i in path),tuple(signatures[p] for p in pairs_in_path)
                target_key=tuple(sorted(pairs_in_path))
                if target_key not in duplicate_targets:
                    for source in seen[key]:
                        if set(source).isdisjoint(path):
                            hits.append((source,path,slots))
                            duplicate_targets.add(target_key)
                            break
                seen[key].append(path)
        matches[name]=hits
    return matches


def as_matches(names, offers):
    return [Match(i,source,target,slots) for i,name in enumerate(names) for source,target,slots in offers[name]]
