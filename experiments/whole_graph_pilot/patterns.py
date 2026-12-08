"""Enumerate complete directed stud interfaces and disjoint copies of attributed paths."""
from collections import defaultdict
from dataclasses import dataclass
import struct


def attributes(edge):
    return edge[4], struct.pack('>d', edge[5]), edge[6], struct.pack('>ddd', *edge[7])


@dataclass(frozen=True)
class Match:
    rule: int
    source: tuple
    target: tuple
    slots: tuple


def inspect_graph(graph, proposals):
    nodes, edges = graph
    pairs = defaultdict(list)
    for slot, (a, _, b, *_) in enumerate(edges):
        pairs[a, b].append(slot)
    groups = {pair: tuple(sorted(slots, key=lambda i: (edges[i][1], edges[i][3], attributes(edges[i]), i)))
              for pair, slots in pairs.items()
              if pair[0] != pair[1] and (pair[1], pair[0]) not in pairs and all(edges[i][4] == 0 for i in slots)}
    outgoing = defaultdict(list)
    for a, b in sorted(groups):
        outgoing[a].append(b)
    signatures = {pair: tuple((edges[i][1], edges[i][3], attributes(edges[i])) for i in slots)
                  for pair, slots in groups.items()}
    offers, evidence = [], []
    for rule, spec in enumerate(proposals):
        witnesses = set()
        if spec['operation'] == 'port_run':
            for pair, slots in groups.items():
                p, q, attr = signatures[pair][0]
                if (len(slots) >= spec['min_contacts'] and not attr[2] and attr[3] == bytes(24)
                    and all(x == (p+j, q+j, attr) for j, x in enumerate(signatures[pair]))):
                    witnesses.add(pair)
                    offers.append(Match(rule, (), pair, (slots,)))
        else:
            paths = sorted(groups) if spec['links'] == 1 else [
                (a,b,c) for a,b in sorted(groups) for c in outgoing[b] if c != a]
            seen = defaultdict(list)
            for path in paths:
                links = tuple(zip(path, path[1:]))
                key = tuple(nodes[i] for i in path), tuple(signatures[pair] for pair in links)
                for source in seen[key]:
                    if set(source).isdisjoint(path):
                        witnesses.add(source + path)
                        # Only the first available earlier example is offered as a coding reference.
                        offers.append(Match(rule, source, path, tuple(groups[pair] for pair in links)))
                        break
                seen[key].append(path)
            # Check named witnesses directly, including later references in either order.
            for example in spec['witnesses'].values():
                k = spec['links']+1
                left, right = tuple(example[:k]), tuple(example[k:])
                if all(i < len(nodes) for i in example) and set(left).isdisjoint(right):
                    left_links, right_links = list(zip(left,left[1:])), list(zip(right,right[1:]))
                    if (all(pair in groups for pair in left_links+right_links)
                        and tuple(nodes[i] for i in left) == tuple(nodes[i] for i in right)
                        and [signatures[p] for p in left_links] == [signatures[p] for p in right_links]):
                        witnesses.add(tuple(example))
        evidence.append(witnesses)
    return offers, evidence
