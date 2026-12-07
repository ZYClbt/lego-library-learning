"""Re-score the existing baseline libraries over the shared ordinary graph codec."""
import hashlib
import json
import os
import struct

import numpy as np

from frozen import FOLDER, w
from cohorts import OUTPUT, graphs, read_json, split_rows
from dreamcoder_bits import DEFAULT, TYPES, atom, bindings, frozen_macros, template_wire
from field_macros import LIBRARY, candidates
from matched import graph_codec
from ordinary import BitCount, contact_payload, dictionary_header, fit_dictionary, grouped_contacts
from streams import STEMS, exact
from subdue_bits import Call, GraphIndex, matches, motif_data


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


def contact_values(edge):
    return (*edge[:5], struct.pack('>d', edge[5]), edge[6], struct.pack('>ddd', *edge[7]))


def contact_graph(stream, dictionary, template, graph=None, mode=None, hit_indices=(), usage=None):
    """One-contact sensitivity. Group headers already provide both endpoint arguments."""
    nodes, edges = graph or ((), ())
    n = w.gamma(stream, len(nodes))
    e = w.gamma(stream, len(edges))
    enabled = stream.code(int(mode is not None), 1)
    sparse = enabled and stream.code(int(mode == 'sparse'), 1)
    scheduled = set()
    if sparse:
        previous = -1
        for j in range(w.gamma(stream, len(hit_indices))):
            previous += 1 + w.gamma(stream, hit_indices[j]-previous-1 if hit_indices else 0)
            scheduled.add(previous)
    visit = 0
    decoded_nodes = []
    for i in range(n):
        stem, color = nodes[i] if graph else (0, 0)
        decoded_nodes.append((dictionary.field(stream, 'stem', stem), dictionary.field(stream, 'color', color)))

    def payload(stream, dictionary, a, b, edge):
        nonlocal visit
        assignment = bindings(template, contact_values(edge)) if edge is not None else None
        use_template = visit in scheduled if sparse else stream.code(int(assignment is not None), 1)
        visit += 1
        if not use_template:
            return contact_payload(stream, dictionary, a, b, edge)
        values = {template[0][1]: a, template[2][1]: b}
        for j, (variable, key) in enumerate(template):
            if variable and key not in values:
                # The only remaining argument in the frozen dc1 invention is a port.
                assert TYPES[j] == 'port'
                values[key] = atom(stream, TYPES[j], assignment[key] if assignment else DEFAULT[j])
        fields = [values[key] if variable else key for variable, key in template]
        if usage is not None:
            usage.append(1)
        return (*fields[:5], struct.unpack('>d', fields[5])[0], fields[6], struct.unpack('>ddd', fields[7]))

    restored = grouped_contacts(stream, dictionary, n, e, edges, payload=payload if enabled else contact_payload)
    return decoded_nodes, restored


def choose_contact_mode(graph, dictionary, template) -> tuple:
    nodes, edges = graph
    hits = []

    def inspect_contact(stream, dictionary, a, b, edge):
        hits.append(bindings(template, contact_values(edge)) is not None)
        return edge

    # Grouped traversal is deterministic, including for interleaved contact pairs.
    grouped_contacts(BitCount(), dictionary, len(nodes), len(edges), edges, payload=inspect_contact)
    indices = tuple(i for i, matches_template in enumerate(hits) if matches_template)

    def length(mode):
        counter = BitCount()
        contact_graph(counter, dictionary, template, graph, mode, indices)
        return counter.size

    return min((None, 'dense', 'sparse'), key=length), indices


def header(stream, dictionary, motifs, templates):
    ordinary = dictionary_header(stream, dictionary)
    table_end = stream.pos if isinstance(stream, w.Reader) else len(stream.data)
    count = w.gamma(stream, len(motifs))
    decoded_motifs = [graph_codec(stream, ordinary, {}, {}, [], motifs[i] if motifs else None) for i in range(count)]
    decoded_templates = [template_wire(stream, templates[i] if templates else ())
                         for i in range(w.gamma(stream, len(templates)))]
    assert w.gamma(stream, 0) == 0
    return ordinary, decoded_motifs, decoded_templates, table_end


def score(data, dictionary, motifs=(), templates=()) -> dict:
    writer = w.Writer()
    _, _, _, dictionary_bits = header(writer, dictionary, motifs, templates)
    library_bits = len(writer.data)-dictionary_bits
    w.gamma(writer, len(data))
    rows = {}
    for row, graph in data.items():
        before = len(writer.data)
        if templates:
            mode, indices = choose_contact_mode(graph, dictionary, templates[0])
            usage = []
            contact_graph(writer, dictionary, templates[0], graph, mode, indices, usage)
            count = len(usage)
        else:
            calls = choose_motifs(graph, dictionary, motifs) if motifs else ()
            motif_graph(writer, dictionary, motifs, graph, calls)
            count = len(calls)
        rows[row] = dict(body_bits=len(writer.data)-before, calls=count)
    # (ceil(B/8),) uint8 - complete stream in most-significant-bit order, padded with zeros.
    packed = np.packbits(np.frombuffer(writer.data, dtype=np.uint8)).tobytes()
    reader = w.Reader(np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).tobytes())
    shared, decoded_motifs, decoded_templates, _ = header(reader, None, (), ())
    assert w.gamma(reader) == len(data)
    for original in data.values():
        rebuilt = (contact_graph(reader, shared, decoded_templates[0]) if decoded_templates
                   else motif_graph(reader, shared, decoded_motifs))
        assert exact(rebuilt) == exact(original)
    assert reader.pos == len(writer.data)
    return dict(total_bits=reader.pos, dictionary_bits=dictionary_bits, library_bits=library_bits,
                body_bits=sum(row['body_bits'] for row in rows.values()), calls=sum(row['calls'] for row in rows.values()),
                models_with_calls=sum(row['calls'] > 0 for row in rows.values()), by_row=rows,
                packed_sha256=hashlib.sha256(packed).hexdigest(), verified=len(data))


def main() -> None:
    controls = read_json(os.path.join(FOLDER, 'matched.json'))
    dictionary = fit_dictionary(w.graph_fields(graph) for graph in graphs('train'))
    stitch = candidates(LIBRARY)
    dc = frozen_macros(os.path.join(OUTPUT, 'dreamcoder_local.lego'))
    assert sum(map(len, stitch.values())) == 13 and [op for op, _ in dc] == ['yaw', 'connect']
    template = dc[1][1]
    assert template[0][0] and template[2][0] and template[0][1] != template[2][1]
    catalog = {stem: i for i, stem in enumerate(STEMS)}
    motifs = [motif_data(t, catalog) for t in read_json(os.path.join(OUTPUT, 'subdue_patterns.json'))]
    assert all(len(nodes) >= 2 and len(edges) >= 1 for nodes, edges in motifs)
    chosen = read_json(os.path.join(OUTPUT, 'subdue.json'))['selected_native_indices']
    result = dict(stitch_field_definitions=sum(map(len, stitch.values())), dc_field_definitions=1,
                  dc_single_contact_definitions=1, subdue_definitions=len(motifs), subdue_previous_subset=len(chosen))
    for split in ('historical', 'fresh'):
        data = {row: w.graph_fields(graph) for row, graph in zip(split_rows()[split], graphs(split), strict=True)}
        result[split] = {}
        for name, library, templates in [('ordinary', (), ()), ('stitch', (), ()), ('dc_multi_record', (), ()),
                                          ('dc_single_contact', (), (template,)), ('subdue_full', motifs, ()),
                                          ('subdue_previous_subset', [motifs[i] for i in chosen], ())]:
            metric = score(data, dictionary, library, templates)
            ordinary = controls[split]['ordinary']
            if not library and not templates:
                assert metric['packed_sha256'] == ordinary['packed_sha256']
            metric['net_bits'] = ordinary['total_bits'] - metric['total_bits']
            result[split][name] = metric
            print(split, name, metric['net_bits'], metric['calls'], flush=True)
    with open(os.path.join(FOLDER, 'frozen_baselines.json'), 'w') as out:
        json.dump(result, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
