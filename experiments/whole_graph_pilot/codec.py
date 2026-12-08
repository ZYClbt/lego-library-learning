"""Overlay the proposed calls on the existing frozen graph program."""
from dataclasses import dataclass
from ordinary import BitCount, contact_payload
from matched import graph_codec
from frozen import w
from patterns import attributes


@dataclass
class Instruction:
    rule: int
    source: tuple
    target: tuple
    skip: tuple
    slots: tuple
    start: tuple


def wire(stream, dictionary, specs, n, e, item=None):
    index = stream.code(item.rule if item else 0, w.width(len(specs)))
    spec = specs[index]
    copy = spec['operation'] == 'copy_path'
    roles = spec['links']+1 if copy else 2

    def positions(values):
        return tuple(stream.code(values[j] if values else 0, w.width(n)) for j in range(roles))

    source = positions(item.source if item else ()) if copy else ()
    target = positions(item.target if item else ())
    skip = tuple(stream.code(item.skip[j] if item else 0, 1) for j in range(roles)) if copy else ()
    slots = []
    for j in range(roles-1):
        group = item.slots[j] if item else ()
        minimum = 1 if copy else spec['min_contacts']
        count = minimum + w.gamma(stream, len(group)-minimum if group else 0)
        slots.append(tuple(stream.code(group[i] if group else 0, w.width(e)) for i in range(count)))
    start = ()
    if not copy:
        p, q, yaw = item.start if item else (0, 0, 0.)
        start = w.gamma(stream, p), w.gamma(stream, q), dictionary.field(stream, 'yaw', yaw)
    return Instruction(index, source, target, skip, tuple(slots), start)


def expand(graph, instructions):
    nodes, edges = graph
    # Reference interfaces must be complete before any overlay writes.
    sources = {}
    for item in instructions:
        for a, b in zip(item.source, item.source[1:]):
            if (a,b) not in sources:
                sources[a,b] = sorted((edge for edge in edges if edge and (edge[0], edge[2]) == (a,b)),
                                      key=lambda edge: (edge[1], edge[3], attributes(edge)))
    for item in instructions:
        for j, skip in enumerate(item.skip):
            if skip:
                assert nodes[item.target[j]] == ()
                nodes[item.target[j]] = nodes[item.source[j]]
        for j, slots in enumerate(item.slots):
            a, b = item.target[j:j+2]
            if item.source:
                original = sources[item.source[j:j+2]]
                assert len(original) == len(slots)
            for offset, slot in enumerate(slots):
                if item.source:
                    _, p, _, q, *attrs = original[offset]
                    value = (a, p, b, q, *attrs)
                else:
                    p, q, yaw = item.start
                    value = (a, p+offset, b, q+offset, 0, yaw, False, (0.,)*3)
                assert edges[slot] == ()
                edges[slot] = value
    return graph


def body(stream, dictionary, base, specs, graph=None, plan=((), ()), instructions=()):
    # Dimensions here are needed only for the explicit call addresses. The original
    # graph serializer writes its own sizes and is reused unchanged for the fallback.
    if not stream.code(int(bool(instructions)), 1):
        return graph_codec(stream, dictionary, *base, graph, *plan)
    n = w.gamma(stream, len(graph[0]) if graph else 0)
    e = w.gamma(stream, len(graph[1]) if graph else 0)
    count = w.gamma(stream, len(instructions))
    calls = [wire(stream, dictionary, specs, n, e, instructions[i] if instructions else None) for i in range(count)]
    deferred_nodes = [node for item in calls for node, flag in zip(item.target, item.skip) if flag]
    deferred_edges = [slot for item in calls for slots in item.slots for slot in slots]
    decoded = graph_codec(stream, dictionary, *base, graph, *plan,
                          deferred_nodes=deferred_nodes, deferred_edges=deferred_edges)
    return expand(decoded, calls)


def choose_overlay(graph, dictionary, specs, base, plan, offers):
    nodes, edges = graph
    local, roots = plan
    claimed_nodes = {i for _, _, _, o in local for i in o.nodes} | {i for root in roots for i in root.nodes}
    claimed_edges = {i-len(nodes) for _, _, _, o in local for i in o.slots[len(o.nodes):]}
    claimed_edges.update(i for root in roots for seam in root.seams for i in seam)
    ranked = []
    for offer in offers:
        slots = {i for group in offer.slots for i in group}
        if slots & claimed_edges:
            continue
        skip = tuple(i not in claimed_nodes for i in offer.target) if offer.source else ()
        edge = edges[offer.slots[0][0]]
        start = () if offer.source else (edge[1], edge[3], edge[5])
        item = Instruction(offer.rule, offer.source, offer.target, skip, offer.slots, start)
        counter = BitCount()
        wire(counter, dictionary, specs, len(nodes), len(edges), item)
        size = counter.size
        counter = BitCount()
        for node, flag in zip(offer.target, skip):
            if flag:
                dictionary.field(counter, 'stem', nodes[node][0])
                dictionary.field(counter, 'color', nodes[node][1])
        for i in slots:
            contact_payload(counter, dictionary, edges[i][0], edges[i][2], edges[i])
        gain = counter.size + len(offer.slots)*2*w.width(len(nodes)) - size
        if gain > 0:
            ranked.append((gain, item, slots))
    used_edges, skipped_nodes, reference_pairs, target_pairs, source_nodes = set(), set(), set(), set(), set()
    chosen = []
    for _, item, slots in sorted(ranked, key=lambda r: -r[0]):
        sources = set(zip(item.source, item.source[1:]))
        targets = set(zip(item.target, item.target[1:]))
        skipped = {node for node, flag in zip(item.target,item.skip) if flag}
        if (used_edges & slots or reference_pairs & targets or target_pairs & sources
            or skipped & (source_nodes | skipped_nodes) or set(item.source) & skipped_nodes):
            continue
        chosen.append(item)
        used_edges.update(slots)
        source_nodes.update(item.source)
        skipped_nodes.update(skipped)
        reference_pairs.update(sources)
        target_pairs.update(targets)

    def cost(instructions):
        counter = BitCount()
        body(counter, dictionary, base, specs, graph, plan, instructions)
        return counter.size

    return chosen if chosen and cost(chosen) < cost(()) else []
