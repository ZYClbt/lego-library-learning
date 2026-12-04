"""Mine recurrent connected, induced stud subgraphs in the two 80-model cohorts."""
import itertools
import json
import os
from collections import Counter, defaultdict

import numpy as np

from component_subset import DATA, PILOT, OUT, arrays, get_graph


def adjacency(g):
    n = len(g["part_ids"])
    adj = [defaultdict(list) for _ in range(n)]
    yaw = np.rint((np.round(np.degrees(g["edge_yaw"]) % 360, 1) % 360) * 10).astype(int)
    ok = (g["edge_kind"] == 0) & ~g["edge_flip"] & ~(g["edge_rot"] != 0).any(axis=1)
    for (a, pa, b, pb), angle, usable in zip(g["edge_idx"].tolist(), yaw.tolist(), ok.tolist()):
        adj[a][b].append((0, pa, pb, angle) if usable else ())
        adj[b][a].append((1, pb, pa, angle) if usable else ())
    return g["part_ids"].tolist(), [{b: tuple(sorted(v)) for b, v in arm.items()} for arm in adj]


def canonical(nodes, labels, adj, return_order=False):
    # Incident port labels partition vertices invariantly. Enumerate ties for an exact canonical key.
    groups = defaultdict(list)
    for n in nodes:
        local = tuple(sorted((labels[j], adj[n][j]) for j in nodes if j in adj[n]))
        groups[labels[n], local].append(n)
    best = None
    for pieces in itertools.product(*(itertools.permutations(groups[key]) for key in sorted(groups))):
        order = sum(pieces, ())
        edges = tuple((i,j,adj[n][m]) for i,n in enumerate(order) for j,m in enumerate(order[i+1:],i+1)
                      if m in adj[n])
        key = tuple(labels[n] for n in order), edges
        if best is None or key < best:
            best = key
            best_order = order
    return (best, best_order) if return_order else best


def survey(archive, rows, stems, max_size=None, support_details=False):
    graphs = {r: adjacency(get_graph(archive,r)) for r in rows}
    frontier = {r:{(i,) for i in range(len(labels))} for r,(labels,_) in graphs.items()}
    summary = {}
    largest = max(len(labels) for labels, _ in graphs.values())
    for size in range(2, min(largest, max_size or largest) + 1):
        groups = defaultdict(lambda: defaultdict(list))
        for r, parents in frontier.items():
            labels, adj = graphs[r]
            seen = set()
            for nodes in sorted(parents):
                for m in set().union(*(adj[i] for i in nodes)).difference(nodes):
                    child = tuple(sorted((*nodes,m)))
                    if child in seen:
                        continue
                    seen.add(child)
                    if any(() in adj[i].get(m, ()) for i in nodes):
                        continue
                    groups[canonical(child,labels,adj)][r].append(child)
        frequent = {k: hits for k,hits in groups.items() if len(hits)>=2}
        frontier = defaultdict(set)
        for hits in frequent.values():
            for r, occurrences in hits.items():
                frontier[r].update(occurrences)
        mixed = {k:v for k,v in frequent.items() if len(set(k[0]))>=2}
        examples = []
        for k in sorted(mixed,key=lambda k:(-len(mixed[k]),-len(set(k[0])),k))[:2]:
            hits = mixed[k]
            examples.append(dict(parts=dict(Counter(stems[i] for i in k[0])), contacts=sum(len(v) for _,_,v in k[1]),
                                 support=len(hits), witnesses={r:min(ns) for r,ns in sorted(hits.items())}))
        summary[size]=dict(recurrent=len(frequent), mixed=len(mixed), models=len(frontier),
                           examples=examples)
        if support_details:
            summary[size]["mixed_support_histogram"] = dict(sorted(Counter(map(len,mixed.values())).items()))
            summary[size]["mixed_models"] = len({r for hits in mixed.values() for r in hits})
        print(size,len(frequent),len(mixed),len(frontier),flush=True)
        if not frequent:
            break
    return summary


if __name__ == "__main__":
    with open(os.path.join(DATA,"part_names.json")) as src:
        stems=list(json.load(src))
    a=arrays("sft")
    with open(os.path.join(PILOT,"models.jsonl")) as src:
        pilot=[json.loads(s)["sft_row"] for s in src]
    with open(os.path.join(OUT,"sft_rows.json")) as src:
        enriched=json.load(src)
    result={label:survey(a,rows,stems) for label,rows in (("pilot",pilot),("enriched",enriched))}
    with open(os.path.join(OUT,"larger_components.json"),"w") as out:
        json.dump(result,out,indent=2)
        out.write("\n")
