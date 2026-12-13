"""Apply the multi-record criterion to the three frozen baseline libraries."""
import ast
import collections
from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import hashlib
import numpy as np
from baselines.common import KINDS
from src.wire import exact
from src.ordinary import dictionary_header, grouped_contacts
from src.codec import graph_codec

from src import wire as w
from src.data import INPUTS, OUT, STEMS, save, study_graphs
from src.ordinary import BitCount, fit_dictionary
from src.codec import measure

LIBRARIES = Path(os.environ.get("LEGO_BASELINES", INPUTS / "baselines"))


def raw_part(stream, node=(0, 0)) -> tuple:
    return w.typed(stream, "stem", node[0]), w.gamma(stream, node[1])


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


def select_motifs(training, motifs):
    """Select nonoverlapping positive-gain patterns in discovery order on training data."""
    indices = {row: GraphIndex(graph) for row, graph in training.items()}
    occupied = {row: set() for row in indices}
    accepted = []
    for i, motif in enumerate(motifs):
        ordinal = len(accepted)
        additions = {row: select_calls(index, motif, ordinal, occupied[row]) for row, index in indices.items()}
        definition_cost = length(definition, motif) + w.bits(ordinal + 1) - w.bits(ordinal)
        if sum(gain for _, gain in additions.values()) <= definition_cost:
            continue
        accepted.append(i)
        for row, (calls, _) in additions.items():
            for call in calls:
                occupied[row].update(call.nodes)


    return [motifs[i] for i in accepted]


def check_single_record_libraries():
    # A field abbreviation or a single contact cannot trigger a multi-record call.
    for filename, expected in [("stitch.lego", 13), ("dreamcoder.lego", 2)]:
        tree = ast.parse((LIBRARIES / filename).read_text())
        assert len(tree.body) == expected
        for fn in tree.body:
            assert len(fn.body) == 1 and isinstance(fn.body[0], ast.Return)
            calls = [node for node in ast.walk(fn) if isinstance(node, ast.Call)]
            assert len(calls) == 1 and calls[0].func.id in {"color", "yaw", "flip", "rot", "connect"}


def motif_graph(stream, dictionary, motifs, graph=None, calls=()):
    nodes, edges = graph or ((), ())
    n = w.gamma(stream, len(nodes))
    e = w.gamma(stream, len(edges))
    restored_nodes, restored_edges = [None]*n, [None]*e
    if motifs and stream.code(int(bool(calls)), 1):
        ordered = sorted(calls, key=lambda call: min(call.nodes))
        previous = -1
        for i in range(w.gamma(stream, len(ordered))):
            call = ordered[i] if ordered else None
            first = previous + 1 + w.gamma(stream, min(call.nodes)-previous-1 if call else 0)
            previous = first
            labels, contacts = motifs[w.gamma(stream, call.rule if call else 0)]
            anchor = stream.code(call.nodes.index(first) if call else 0, w.width(len(labels)))
            positions = [first if j == anchor else stream.code(call.nodes[j] if call else 0, w.width(n))
                         for j in range(len(labels))]
            for position, label in zip(positions, labels, strict=True):
                assert restored_nodes[position] is None
                restored_nodes[position] = label
            for j, (a, p, b, q, *fields) in enumerate(contacts):
                slot = stream.code(call.edges[j] if call else 0, w.width(e))
                assert restored_edges[slot] is None
                restored_edges[slot] = positions[a], p, positions[b], q, *fields
    for j, node in enumerate(restored_nodes):
        if node is None:
            part, color = nodes[j] if graph else (0, 0)
            restored_nodes[j] = dictionary.field(stream, 'stem', part), dictionary.field(stream, 'color', color)
    holes = [i for i, edge in enumerate(restored_edges) if edge is None]
    residual = [edges[i] for i in holes] if graph else ()
    for i, edge in zip(holes, grouped_contacts(stream, dictionary, n, len(holes), residual), strict=True):
        restored_edges[i] = edge
    return restored_nodes, restored_edges


def choose_motifs(graph, dictionary, motifs) -> list:
    index = GraphIndex(graph)
    choices = [Call(i, nodes, edges) for i, motif in enumerate(motifs) for nodes, edges in matches(index, motif)]

    def length(calls):
        counter = BitCount()
        motif_graph(counter, dictionary, motifs, graph, calls)
        return counter.size

    selected, used = [], set()
    cost = length(selected)
    for call in choices:
        if used.isdisjoint(call.nodes):
            proposal = selected + [call]
            size = length(proposal)
            if size < cost:
                selected, cost = proposal, size
                used.update(call.nodes)
    return selected


def header(stream, dictionary, motifs):
    ordinary = dictionary_header(stream, dictionary)
    table_end = stream.pos if isinstance(stream, w.Reader) else len(stream.data)
    count = w.gamma(stream, len(motifs))
    decoded_motifs = [graph_codec(stream, ordinary, {}, {}, [], motifs[i] if motifs else None) for i in range(count)]
    assert w.gamma(stream, 0) == 0
    assert w.gamma(stream, 0) == 0
    return ordinary, decoded_motifs, table_end


def score(data, dictionary, motifs) -> dict:
    writer = w.Writer()
    _, _, dictionary_bits = header(writer, dictionary, motifs)
    library_bits = len(writer.data) - dictionary_bits
    w.gamma(writer, len(data))
    rows = {}
    for row, graph in data.items():
        before = len(writer.data)
        calls = choose_motifs(graph, dictionary, motifs)
        motif_graph(writer, dictionary, motifs, graph, calls)
        rows[row] = len(writer.data) - before
    # (ceil(B/8),) uint8 - complete stream in most-significant-bit order.
    packed = np.packbits(np.frombuffer(writer.data, dtype=np.uint8)).tobytes()
    reader = w.Reader(np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).tobytes())
    shared, decoded, _ = header(reader, None, ())
    assert w.gamma(reader) == len(data)
    for original in data.values():
        assert exact(motif_graph(reader, shared, decoded)) == exact(original)
    assert reader.pos == len(writer.data)
    return dict(total_bits=reader.pos, dictionary_bits=dictionary_bits, library_bits=library_bits,
                body_bits=sum(rows.values()), by_row=rows, count_bits=w.bits(len(rows)),
                packed_sha256=hashlib.sha256(packed).hexdigest(), verified=len(rows))


def main():
    check_single_record_libraries()
    catalog = {stem: i for i, stem in enumerate(STEMS)}
    motifs = [motif_data(m, catalog) for m in json.loads((LIBRARIES / "subdue.json").read_text())]
    training = {r: w.graph_fields(g) for r, g in study_graphs("train").items()}
    dictionary = fit_dictionary(training.values())
    subset = select_motifs(training, motifs)
    result = {"discovered": len(motifs), "selected": len(subset)}
    for split in ("train", "test"):
        data = {r: w.graph_fields(g) for r, g in study_graphs(split).items()}
        ordinary = measure(data, dictionary, {}, {}, [], {})
        result[split] = {"ordinary": ordinary, "stitch": ordinary, "dreamcoder": ordinary,
                         "subdue": score(data, dictionary, subset)}
    save(OUT / "rq1/baselines.json", result)


if __name__ == "__main__":
    main()
