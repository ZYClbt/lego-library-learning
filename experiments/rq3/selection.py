"""Greedy library selection by the actual matched-code length on training designs."""
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from src import local as c, wire as w
from src.ordinary import BitCount, grouped_contacts
from src.codec import local_call
from src.rules import fixed_types


def charge(fn, *args):
    counter = BitCount()
    fn(counter, *args)
    return counter.size


def mask(indices):
    return sum((1 << int(i) for i in indices))


@dataclass
class Offer:
    occurrence: object
    nodes: int
    edges: int
    anchor: int
    gain: int


class Costs:

    def __init__(self, graph, dictionary):
        (nodes, edges) = graph
        self.nodes = [charge(dictionary.field, 'stem', s) + charge(dictionary.field, 'color', col) for (s, col) in nodes]
        groups = defaultdict(list)
        for (slot, (a, _, b, *_)) in enumerate(edges):
            groups[tuple(sorted((a, b)))].append(slot)
        self.groups = {}
        self.spaced = []
        for slots in groups.values():
            cost = charge(grouped_contacts, dictionary, len(nodes), len(slots), [edges[i] for i in slots])
            self.groups[slots[0]] = cost
            if slots[-1] - slots[0] + 1 != len(slots):
                self.spaced.append((1 << slots[0], tuple((((1 << b) - (1 << a + 1), b - a - 1) for (a, b) in zip(slots, slots[1:])))))
        self.gap_cost = lru_cache(maxsize=2048)(self._gap_cost)

    def _gap_cost(self, removed):
        total = 0
        for (first, intervals) in self.spaced:
            if first & removed:
                continue
            gaps = [distance - (removed & interval).bit_count() for (interval, distance) in intervals]
            if any(gaps):
                total += sum((w.bits(gap) for gap in gaps))
        return total

    def offer(self, occ, definition, graph, dictionary):
        n = len(graph[0])
        slots = tuple((i - n for i in occ.slots[len(occ.nodes):]))
        anchor = min(occ.nodes)
        cost = charge(local_call, dictionary, {0: definition}, {}, anchor, None, (0, 0, (), occ), [None] * n, [None] * len(graph[1]))
        gross = sum((self.nodes[i] for i in occ.nodes)) + sum((self.groups.get(i, 0) for i in slots))
        return Offer(occ, mask(occ.nodes), mask(slots), anchor, gross - cost)


def add_calls(costs, state, offers):
    """Accept only disjoint calls whose savings cover the change in position codes."""
    (used, removed, anchors) = state
    anchors = list(anchors)
    start_gaps = gaps = costs.gap_cost(removed)
    savings = 0
    accepted = []
    for offer in offers:
        if offer.nodes & used:
            continue
        pos = bisect_left(anchors, offer.anchor)
        prev = anchors[pos - 1] if pos else -1
        delta = w.bits(offer.anchor - prev - 1)
        if pos < len(anchors):
            nxt = anchors[pos]
            delta += w.bits(nxt - offer.anchor - 1) - w.bits(nxt - prev - 1)
        if anchors:
            delta += w.bits(len(anchors) + 1) - w.bits(len(anchors))
        else:
            delta += w.bits(0) + w.bits(1)
        new_mask = removed | offer.edges
        new_gaps = costs.gap_cost(new_mask)
        if offer.gain + gaps - new_gaps > delta:
            accepted.append(offer.occurrence)
            anchors.insert(pos, offer.anchor)
            used |= offer.nodes
            (removed, gaps) = (new_mask, new_gaps)
            savings += offer.gain - delta
    return (savings + start_gaps - gaps, (used, removed, tuple(anchors)), accepted)


def matching_offers(items, candidates, data, dictionary):
    costs = {row: Costs(graph, dictionary) for (row, graph) in data.items()}
    by_topology = defaultdict(list)
    by_types = defaultdict(list)
    for (index, (rule, _)) in enumerate(candidates):
        constraints = [(i, x) for (i, x) in enumerate(rule.exprs) if x != i]
        entry = (index, c.fields(rule), constraints)
        if fixed_types(rule):
            by_types[rule.topology, rule.exprs[:rule.topology[0]]].append(entry)
        else:
            by_topology[rule.topology].append(entry)
    offers = [defaultdict(list) for _ in candidates]
    for (topo, _, occ) in items:
        vals = occ.values
        general = by_topology.get(topo, [])
        concrete = by_types.get((topo, vals[:topo[0]]), [])
        for (index, definition, constraints) in general + concrete:
            if all((vals[i] == (vals[x] if isinstance(x, int) else x) for (i, x) in constraints)):
                offers[index][occ.row].append(costs[occ.row].offer(occ, definition, data[occ.row], dictionary))
    for candidate in offers:
        for (row, opts) in candidate.items():
            opts.sort(key=lambda o: (-o.gain, o.anchor, o.occurrence.slots))
    return (costs, offers)


def select(candidates, costs, offers, *, frozen=False, budget=20):
    (chosen, library, trace) = ([], {}, [])
    states = {r: (0, 0, ()) for r in costs}
    calls = defaultdict(list)
    definitions = [c.fields(rule) for (rule, _) in candidates]
    definition_bits = [8 + charge(w.construct, d) for d in definitions]
    while len(chosen) < min(budget, len(candidates)):
        best = None
        for i in range(len(chosen), len(chosen) + 1) if frozen else range(len(candidates)):
            if i in chosen:
                continue
            new = {row: add_calls(costs[row], states[row], opts) for (row, opts) in offers[i].items()}
            body_gain = sum((item[0] for item in new.values())) - (len(costs) if not chosen else 0)
            net = body_gain - definition_bits[i] - w.bits(len(chosen) + 1) + w.bits(len(chosen))
            if best is None or net > best[0]:
                best = (net, i, new)
        if best is None or (best[0] <= 0 and (not frozen)):
            break
        (net, i, new) = best
        key = len(chosen)
        chosen.append(i)
        library[key] = definitions[i]
        trace.append(net)
        for (row, (_, state, accepted)) in new.items():
            states[row] = state
            calls[row].extend(((0, key, (), occ) for occ in accepted))
    return (chosen, library, {row: (items, []) for (row, items) in calls.items()}, trace)
