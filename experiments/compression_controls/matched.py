"""Measure the incremental value of frozen construction functions over ordinary coding."""
import ast
import hashlib
import json
import os

import numpy as np

from frozen import FOLDER, c, dataset, root_calls, upper_definitions, w
from ordinary import BitCount, dictionary_header, fit_dictionary, grouped_contacts
from streams import exact


def local_call(stream, dictionary, rules, helpers, first, hint, record, nodes, edges):
    reading = isinstance(stream, w.Reader)
    rule_id, choices, occurrence = (0, (), None) if reading else record[1:]
    rule_id = hint[1] if hint else stream.code(rule_id, 8)
    count, topology, fields = rules[rule_id]
    primary = stream.code(0 if reading else occurrence.nodes.index(first), w.width(count))
    members = [first if j == primary else stream.code(0 if reading else occurrence.nodes[j], w.width(len(nodes)))
               for j in range(count)]
    slots = [stream.code(0 if reading else occurrence.slots[count+j]-len(nodes), w.width(len(edges)))
             for j in range(len(topology))]
    groups = c.eligible(rules[rule_id])
    selected = {}
    if stream.code(int(bool(choices)), 1):
        for j in range(1 + stream.code(int(len(choices) == 2), 1)):
            role, helper = (0, 0) if reading else choices[j]
            roles = sorted(groups)
            role = roles[stream.code(0 if reading else roles.index(role), w.width(len(roles)))]
            selected[role] = stream.code(helper, 5)
    inferred = {fields[pos][1] for role in selected for pos in groups[role] if fields[pos][0]}
    values = {}
    for pos, (kind, (variable, key)) in enumerate(zip(w.field_types(count, len(topology)), fields, strict=True)):
        if variable and key not in inferred and key not in values:
            value = 0 if reading else ast.literal_eval(occurrence.values[pos])
            if kind == 'stem' and not reading:
                value = c.vocab[value]
            values[key] = dictionary.field(stream, kind, value)

    def value_at(pos):
        variable, key = fields[pos]
        return values[key] if variable else key

    for role, helper in selected.items():
        ports = c.spatial.ports(c.stems[value_at(role//2)], role % 2, helpers[helper])
        for pos, port in zip(groups[role], ports, strict=True):
            if fields[pos][0]:
                values.setdefault(fields[pos][1], port)
            assert value_at(pos) == port
    for j, member in enumerate(members):
        assert nodes[member] is None
        nodes[member] = (value_at(j), value_at(count+j))
    for j, ((a, b), slot) in enumerate(zip(topology, slots, strict=True)):
        pos = 2*count + 3*j
        assert edges[slot] is None
        edges[slot] = (members[a], value_at(pos), members[b], value_at(pos+1), 0,
                       value_at(pos+2), False, (0.,)*3)
    return members


def graph_codec(stream, dictionary, rules, helpers, definitions, graph=None, calls=(), roots=(), *, deferred_nodes=(), deferred_edges=()):
    source_nodes, source_edges = graph or ([], [])
    n = w.gamma(stream, len(source_nodes))
    e = w.gamma(stream, len(source_edges))
    nodes, edges = [None]*n, [None]*e
    for i in deferred_nodes:
        nodes[i] = ()
    for i in deferred_edges:
        edges[i] = ()
    by_node = {min(record[3].nodes): record for record in calls}
    scheduled, joints, extra = {}, {}, set()
    if rules and stream.code(int(bool(calls or roots)), 1):
        c.encoding_edges = source_edges
        scheduled, joints = c.schedule(stream, n, e, definitions, rules, roots)
        # Explicit anchor deltas avoid charging one function tag for every ordinary brick.
        ordered = sorted(by_node.keys() - scheduled.keys())
        previous = -1
        for j in range(w.gamma(stream, len(ordered))):
            delta = w.gamma(stream, ordered[j]-previous-1 if ordered else 0)
            previous += delta+1
            extra.add(previous)
    resolved = {}
    for first in range(n):
        if nodes[first] is not None:
            continue
        hint = scheduled.get(first)
        if first in extra or (hint and hint[0] == 'r'):
            resolved[first] = local_call(stream, dictionary, rules, helpers, first, hint, by_node.get(first), nodes, edges)
        else:
            stem, color = source_nodes[first] if graph else (0, 0)
            nodes[first] = (hint[1] if hint else dictionary.field(stream, 'stem', stem),
                            dictionary.field(stream, 'color', color))
            resolved[first] = [first]
    for slot, ((a, left), p, (b, right), q, yaw) in joints.items():
        assert edges[slot] is None
        edges[slot] = (resolved[a][left], p, resolved[b][right], q, 0, yaw, False, (0.,)*3)
    holes = [i for i, edge in enumerate(edges) if edge is None]
    residual = [source_edges[i] for i in holes] if graph else ()
    for slot, edge in zip(holes, grouped_contacts(stream, dictionary, n, len(holes), residual), strict=True):
        edges[slot] = edge
    return nodes, edges


def choose_calls(graph, dictionary, rules, helpers, definitions, records, roots):
    records = sorted(records, key=lambda record: min(record[3].nodes))
    anchors = {min(record[3].nodes): i for i, record in enumerate(records)}
    dependencies = [{anchors[min(child.nodes)] for child in root.children if child.sym[0] == 'r'} for root in roots]
    costs = {}

    def evaluate(local, upper):
        key = frozenset(local), frozenset(upper)
        if key not in costs:
            counter = BitCount()
            graph_codec(counter, dictionary, rules, helpers, definitions, graph,
                        [records[i] for i in sorted(local)], [roots[i] for i in sorted(upper)])
            costs[key] = counter.size
        return costs[key]

    def improve(local, upper, add):
        cost = evaluate(local, upper)
        for j, required in enumerate(dependencies):
            alternatives = [(local | required, upper | {j})] if add else [
                (local, upper - {j}), (local - required, upper - {j})]
            for candidate, candidate_upper in alternatives:
                length = evaluate(candidate, candidate_upper)
                if length < cost:
                    local, upper, cost = candidate, candidate_upper, length
        protected = set().union(*(dependencies[j] for j in upper))
        for i in range(len(records)):
            if i in protected:
                continue
            candidate = local | {i} if add else local - {i}
            length = evaluate(candidate, upper)
            if length < cost:
                local, cost = candidate, length
        return local, upper

    forward = improve(set(), set(), True)
    backward = improve(set(range(len(records))), set(range(len(roots))), False)
    local, upper = min([forward, backward], key=lambda pair: evaluate(*pair))
    return [records[i] for i in sorted(local)], [roots[i] for i in sorted(upper)]


def measure(data, dictionary, rules, helpers, definitions, plans):
    writer = w.Writer()
    dictionary_header(writer, dictionary)
    dict_bits = len(writer.data)
    c.library(writer, rules, helpers)
    w.gamma(writer, len(definitions))
    for definition in definitions:
        c.production(writer, definition)
    lib_bits = len(writer.data) - dict_bits
    w.gamma(writer, len(data))
    per_row = {}
    for row, graph in data.items():
        before = len(writer.data)
        graph_codec(writer, dictionary, rules, helpers, definitions, graph, *plans.get(row, ((), ())))
        per_row[row] = len(writer.data)-before
    # (ceil(B/8),) uint8 - the complete stream packed in most-significant-bit order.
    packed = np.packbits(np.frombuffer(writer.data, dtype=np.uint8)).tobytes()
    reader = w.Reader(np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).tobytes())
    restored_dictionary = dictionary_header(reader)
    rs, hs = c.library(reader, {}, {})
    defs = [c.production(reader) for _ in range(w.gamma(reader))]
    assert w.gamma(reader) == len(data)
    for graph in data.values():
        assert exact(graph_codec(reader, restored_dictionary, rs, hs, defs)) == exact(graph)
    assert reader.pos == len(writer.data)
    return dict(total_bits=reader.pos, dictionary_bits=dict_bits, library_bits=lib_bits,
                count_bits=w.bits(len(data)), body_bits=sum(per_row.values()), by_row=per_row,
                packed_sha256=hashlib.sha256(packed).hexdigest(), verified=len(data))


if __name__ == '__main__':
    train = dataset('train')[0]
    dictionary = fit_dictionary(train.values())
    definitions = upper_definitions()
    result = {'training_designs': len(train), 'dictionary_sizes': {k: len(v) for k, v in dictionary.entries.items()}}
    for split in ('historical', 'fresh'):
        data, calls, rules, helpers = dataset(split)
        roots = root_calls(data, calls, definitions)
        plans = {}
        for j, (row, graph) in enumerate(data.items(), 1):
            plans[row] = choose_calls(graph, dictionary, rules, helpers, definitions, calls.get(row, ()), roots[row])
            if j % 20 == 0:
                print(split, j, 'designs encoded', flush=True)
        ordinary = measure(data, dictionary, {}, {}, [], {})
        learned = measure(data, dictionary, rules, helpers, definitions, plans)
        assert ordinary['dictionary_bits'] == learned['dictionary_bits'] and learned['library_bits'] == 9363
        result[split] = dict(ordinary=ordinary, learned=learned, net_bits=ordinary['total_bits']-learned['total_bits'],
                             local_calls=sum(len(x) for x, _ in plans.values()),
                             composite_calls=sum(len(x) for _, x in plans.values()))
        print(split, 'A, B, net bits:', ordinary['total_bits'], learned['total_bits'], result[split]['net_bits'], flush=True)
    with open(os.path.join(FOLDER, 'matched.json'), 'w') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
