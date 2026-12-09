"""Build disjoint, outcome-blind matched cohorts around pre-nominated interfaces."""
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../server_baselines'))
from cohorts import split_rows
from component_subset import arrays, get_graph


def rank(*parts) -> str:
    return hashlib.sha256((':'.join(map(str,(20261209,*parts)))).encode()).hexdigest()


def inventory(g) -> tuple:
    return tuple(sorted(map(int,g['part_ids'])))


def interfaces(g) -> dict:
    result = defaultdict(list)
    for i,(a,_,b,_) in enumerate(g['edge_idx']):
        if a != b:
            result[tuple(sorted((int(a),int(b))))].append(i)
    return result


def type_pair(g, pair) -> tuple:
    return tuple(sorted(int(g['part_ids'][i]) for i in pair))


def build():
    full = arrays('sft')
    original = split_rows()
    excluded = set(sum(original.values(), []))
    known_types, support = set(), Counter()
    for row in original['train']:
        g = get_graph(full,row)
        known_types.update(inventory(g))
        support.update({type_pair(g,p) for p in interfaces(g)})
    excluded_inventories = {inventory(get_graph(full,r)) for r in excluded}
    buckets = {'novel':[], 'familiar':[]}
    for row in map(int,np.flatnonzero((np.diff(full['node_ptr'])>=60)&(np.diff(full['node_ptr'])<=120))):
        if row in excluded:
            continue
        g=get_graph(full,row)
        inv=inventory(g)
        if not set(inv)<=known_types or inv in excluded_inventories:
            continue
        edges=len(g['edge_kind'])
        if not edges or 5*int(np.count_nonzero(g['edge_kind']<=1))<4*edges:
            continue
        links=interfaces(g)
        distinct={p:type_pair(g,p) for p in links if g['part_ids'][p[0]]!=g['part_ids'][p[1]]}
        novel=any(support[t]==0 for t in distinct.values())
        choices=[p for p,t in distinct.items() if (support[t]==0)==novel and all(
            g['edge_kind'][i]==0 and not g['edge_flip'][i] and not np.signbit(g['edge_rot'][i]).any()
            and not g['edge_rot'][i].any() for i in links[p])]
        if not choices:
            continue
        target=min(choices,key=lambda p:rank('target',row,*p))
        t=distinct[target]
        record=dict(row=row,target=target,types=t,slots=links[target],training_design_support=support[t],
                    bricks=len(inv),contacts=edges,distinct_parts=len(set(inv)))
        buckets['novel' if novel else 'familiar'].append((inv,record))
    pairs=[]
    used=set()
    for inv,r in sorted(buckets['novel'],key=lambda x:rank('order',x[1]['row'])):
        if inv in used:
            continue
        def distance(other):
            s=other[1]
            return (abs(len(s['slots'])-len(r['slots'])), abs(s['bricks']-r['bricks']),
                    abs(s['contacts']-r['contacts']),abs(s['distinct_parts']-r['distinct_parts']),rank('tie',s['row']))
        available=[x for x in buckets['familiar'] if x[0] not in used and x[0]!=inv]
        if not available:
            break
        control_inv,control=min(available,key=distance)
        pairs.append(dict(novel=r,familiar=control))
        used.update((inv,control_inv))
        if len(pairs)==80:
            break
    assert pairs and len(used)==2*len(pairs)
    within=[]
    for inv,r in sorted(buckets['novel'],key=lambda x:rank('within',x[1]['row'])):
        if inv in used:
            continue
        g=get_graph(full,r['row'])
        links=interfaces(g)
        familiar=[p for p,slots in links.items() if len(set(type_pair(g,p)))==2 and support[type_pair(g,p)] and all(
            g['edge_kind'][i]==0 and not g['edge_flip'][i] and not np.signbit(g['edge_rot'][i]).any()
            and not g['edge_rot'][i].any() for i in slots)]
        if not familiar:
            continue
        p=min(familiar,key=lambda p:(abs(len(links[p])-len(r['slots'])),rank('within-target',r['row'],*p)))
        t=type_pair(g,p)
        control=dict(r,target=p,types=t,slots=links[p],training_design_support=support[t])
        within.append(dict(novel=r,familiar=control))
        used.add(inv)
        if len(within)==80:
            break
    return dict(seed=20261209,training=original['train'],eligible_rows={k:len(v) for k,v in buckets.items()},
                pairs=pairs,within=within)


if __name__=='__main__':
    with open(os.path.join(HERE,'split.json'),'w') as out:
        json.dump(build(),out,indent=2)
        out.write('\n')
