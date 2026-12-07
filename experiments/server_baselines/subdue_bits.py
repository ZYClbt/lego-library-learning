"""Encode exact SUBDUE motifs, retaining node roles, contact order and all residuals."""
import ast
import collections
import os
import struct
from dataclasses import dataclass

from cohorts import OUTPUT, graphs, read_json, split_rows
from streams import STEMS, measure, raw_part, save, w
from bricknet_dsl import KINDS


def motif_data(template, catalog):
    labels, edges = template
    nodes = [(catalog[stem], color) for stem, color in labels]
    contacts = []
    for a, b, pa, pb, kind, options in edges:
        fields = ast.literal_eval(options)
        contacts.append((a, pa, b, pb, KINDS.index(kind), fields.get("yaw", 0.),
                         fields.get("flip", False), fields.get("rot", (0.,)*3)))
    return nodes, contacts


def signature(nodes, edge):
    a, p, b, q, kind, yaw, flip, rot = edge
    return nodes[a], p, nodes[b], q, kind, struct.pack(">dddd", yaw, *rot), flip


def length(encoder, *args):
    stream = w.Writer()
    encoder(stream, *args)
    return len(stream.data)


def definition(stream, motif=((), ())):
    nodes, edges = motif
    n = w.gamma(stream, len(nodes))
    e = w.gamma(stream, len(edges))
    decoded_nodes = [raw_part(stream, nodes[i] if nodes else (0, 0)) for i in range(n)]
    return decoded_nodes, [w.primitive_edge(stream, n, edges[i] if edges else None) for i in range(e)]


class GraphIndex:
    def __init__(self, graph):
        self.nodes, self.edges = graph
        self.hits = collections.defaultdict(list)
        self.node_cost = [1+w.CATALOG_BITS+w.bits(c) for _, c in self.nodes]
        self.edge_cost = []
        for i, edge in enumerate(self.edges):
            self.hits[signature(self.nodes, edge)].append((edge[0], edge[2], i))
            self.edge_cost.append(length(w.primitive_edge, len(self.nodes), edge))


@dataclass
class Call:
    rule: int
    nodes: tuple
    edges: tuple


def matches(index, motif):
    nodes, edges = motif
    lists = [index.hits.get(signature(nodes, e), ()) for e in edges]
    if not all(lists):
        return
    # Anchor on a rare contact; bind adjacent roles before exploring distant ones.
    order = []
    roles = set()
    remaining = set(range(len(edges)))
    while remaining:
        j = min(remaining, key=lambda k: (-len(roles.intersection((edges[k][0], edges[k][2]))),
                                          len(lists[k]), k))
        order.append(j)
        roles.update((edges[j][0], edges[j][2]))
        remaining.remove(j)
    assignments = [None] * len(nodes)
    slots = [None] * len(edges)
    used_nodes, used_edges = set(), set()

    def extend(depth):
        if depth == len(order):
            yield tuple(assignments), tuple(slots)
            return
        j = order[depth]
        left, right = edges[j][0], edges[j][2]
        for a, b, slot in lists[j]:
            if slot in used_edges or (a == b) != (left == right):
                continue
            bindings = {left: a, right: b}
            if any((assignments[k] != v if assignments[k] is not None else v in used_nodes)
                   for k, v in bindings.items()):
                continue
            new = [k for k in bindings if assignments[k] is None]
            for k in new:
                assignments[k] = bindings[k]
                used_nodes.add(bindings[k])
            slots[j] = slot
            used_edges.add(slot)
            yield from extend(depth + 1)
            used_edges.remove(slot)
            for k in new:
                used_nodes.remove(bindings[k])
                assignments[k] = None

    yield from extend(0)


def select_calls(index, motif, rule, occupied):
    nodes, edges = motif
    call_bits = (1 + w.bits(rule) + w.width(len(nodes)) + (len(nodes)-1)*w.width(len(index.nodes))
                 + len(edges)*w.width(len(index.edges)))
    available = set(occupied)
    calls = []
    savings = 0
    for node_ids, edge_ids in matches(index, motif):
        if not available.isdisjoint(node_ids):
            continue
        gain = sum(index.node_cost[i] for i in node_ids) + sum(index.edge_cost[i] for i in edge_ids) - call_bits
        if gain > 0:
            calls.append(Call(rule, node_ids, edge_ids))
            available.update(node_ids)
            savings += gain
    return calls, savings


def plan(split, motifs, filter_training=False):
    indices = {row: GraphIndex(w.graph_fields(g)) for row, g in zip(split_rows()[split], graphs(split), strict=True)}
    schedule = {row: {} for row in indices}
    occupied = {row: set() for row in indices}
    accepted = []
    for i, motif in enumerate(motifs):
        ordinal = len(accepted)
        additions = {row: select_calls(index, motif, ordinal, occupied[row]) for row, index in indices.items()}
        definition_cost = length(definition, motif) + w.bits(ordinal + 1) - w.bits(ordinal)
        if filter_training and sum(gain for _, gain in additions.values()) <= definition_cost:
            continue
        accepted.append(i)
        for row, (calls, _) in additions.items():
            for call in calls:
                occupied[row].update(call.nodes)
                schedule[row][min(call.nodes)] = call
    return accepted, schedule


def make_header(motifs):
    def header(stream):
        count = w.gamma(stream, len(motifs))
        assert w.gamma(stream, 0) == 0
        return [definition(stream, motifs[i] if isinstance(stream, w.Writer) else ((), ())) for i in range(count)]
    return header


def make_body(schedule):
    def body(stream, library, graph, row):
        nodes, edges = graph
        n = w.gamma(stream, len(nodes))
        e = w.gamma(stream, len(edges))
        out_nodes, out_edges = [None]*n, [None]*e
        row_calls = schedule[row] if row is not None else {}
        for first in range(n):
            if out_nodes[first] is not None:
                continue
            call = row_calls.get(first)
            if not stream.code(int(call is not None), 1):
                out_nodes[first] = raw_part(stream, nodes[first] if nodes else (0, 0))
                continue
            rule = w.gamma(stream, call.rule if call else 0)
            labels, contacts = library[rule]
            anchor = stream.code(call.nodes.index(first) if call else 0, w.width(len(labels)))
            positions = [first if j == anchor else stream.code(call.nodes[j] if call else 0, w.width(n))
                         for j in range(len(labels))]
            for pos, label in zip(positions, labels):
                assert out_nodes[pos] is None
                out_nodes[pos] = label
            for j, (a, p, b, q, *fields) in enumerate(contacts):
                slot = stream.code(call.edges[j] if call else 0, w.width(e))
                assert out_edges[slot] is None
                out_edges[slot] = (positions[a], p, positions[b], q, *fields)
        for j in range(e):
            if out_edges[j] is None:
                out_edges[j] = w.primitive_edge(stream, n, edges[j] if edges else None)
        return out_nodes, out_edges
    return body


def main() -> None:
    templates = read_json(os.path.join(OUTPUT, "subdue_patterns.json"))
    catalog = {stem: i for i, stem in enumerate(STEMS)}
    motifs = [motif_data(t, catalog) for t in templates]
    chosen, _ = plan("train", motifs, filter_training=True)
    result = {"discovered": len(motifs), "max_pattern_edges": max(len(m[1]) for m in motifs),
              "selected_native_indices": chosen}
    for mode, library in [("all_frozen", motifs), ("train_bit_selected", [motifs[i] for i in chosen])]:
        result[mode] = {}
        for split in ("historical", "fresh"):
            _, schedule = plan(split, library)
            result[mode][split] = measure(split, make_header(library), make_body(schedule))
            result[mode][split]["calls"] = sum(map(len, schedule.values()))
            result[mode][split]["models_with_calls"] = sum(bool(s) for s in schedule.values())
    save("subdue", result)


if __name__ == "__main__":
    main()
