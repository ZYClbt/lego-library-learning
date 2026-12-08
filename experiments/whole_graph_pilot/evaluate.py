"""Validate the frozen whole-graph proposals and compare complete decodable streams."""
import hashlib
import inspect
import json
import os
import sys
import zlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../compression_controls'))
from frozen import c, dataset, root_calls, upper_definitions, w
from ordinary import BitCount, dictionary_header, fit_dictionary
from matched import choose_calls, graph_codec
from streams import exact, read_json
from codec import Instruction, body, choose_overlay, expand, wire
from patterns import attributes, inspect_graph


def program_blob(proposals: list) -> bytes:
    specs = [{k: v for k, v in p.items() if k in ('operation', 'links', 'min_contacts')} for p in proposals]
    decoder = '\n'.join(inspect.getsource(fn) for fn in (Instruction, attributes, wire, expand, body))
    return zlib.compress(json.dumps(dict(specs=specs, decoder=decoder), separators=(',', ':')).encode(), 9)


def header(stream, dictionary, rules, helpers, definitions, program):
    table = dictionary_header(stream, dictionary)
    rs, hs = c.library(stream, rules, helpers)
    count = w.gamma(stream, len(definitions))
    defs = [c.production(stream, definitions[i] if definitions else None) for i in range(count)]
    size = w.gamma(stream, len(program))
    data = bytes(stream.code(program[i] if program else 0, 8) for i in range(size))
    return table, (rs, hs, defs), data


def evaluate(split, dictionary, proposals, program, prompt_rows):
    data, calls, rules, helpers = dataset(split)
    defs = upper_definitions()
    base = rules, helpers, defs
    roots = root_calls(data, calls, defs)
    writer = w.Writer()
    header(writer, dictionary, *base, program)
    extension_bits = 8*len(program) + w.bits(len(program))
    base_header = len(writer.data) - extension_bits
    w.gamma(writer, len(data))
    baseline_bits = base_header + w.bits(len(data))
    rows = []
    for row, graph in data.items():
        offers, witnesses = inspect_graph(graph, proposals)
        for p, seen in zip(proposals, witnesses, strict=True):
            if split == 'train' and str(row) in p['witnesses']:
                assert tuple(p['witnesses'][str(row)]) in seen, (row, p['name'])
        frozen_plan = choose_calls(graph, dictionary, *base, calls.get(row, ()), roots[row])
        plain = BitCount()
        graph_codec(plain, dictionary, *base, graph, *frozen_plan)
        baseline_bits += plain.size
        overlay = choose_overlay(graph, dictionary, proposals, base, frozen_plan, offers)
        counts = Counter(item.rule for item in overlay)
        before = len(writer.data)
        body(writer, dictionary, base, proposals, graph, frozen_plan, overlay)
        rows.append(dict(row=row, support=[bool(s) for s in witnesses], calls=[counts[i] for i in range(len(proposals))],
                         example=[list(min(s)) if s else None for s in witnesses],
                         baseline_body=plain.size, new_body=len(writer.data)-before))

    # (ceil(B/8),) uint8 - complete cohort stream in most-significant-bit order.
    packed = np.packbits(np.frombuffer(writer.data, dtype=np.uint8)).tobytes()
    reader = w.Reader(np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).tobytes())
    table, restored_base, transmitted = header(reader, None, {}, {}, [], b'')
    assert transmitted == program
    restored_specs = json.loads(zlib.decompress(transmitted))['specs']
    assert w.gamma(reader) == len(data)
    for expected in data.values():
        assert exact(body(reader, table, restored_base, restored_specs)) == exact(expected)
    assert reader.pos == len(writer.data)
    if split != 'train':
        prior = read_json(os.path.join(HERE, '../compression_controls/matched.json'))[split]['learned']
        assert baseline_bits == prior['total_bits']
        assert all(r['baseline_body'] == prior['by_row'][str(r['row'])] for r in rows)
    rest = [r for r in rows if r['row'] not in prompt_rows]
    return dict(verified=len(data), baseline_bits=baseline_bits, extended_bits=reader.pos,
                extension_bits=extension_bits, body_savings=baseline_bits+extension_bits-reader.pos,
                net_bits=baseline_bits-reader.pos, calls=[sum(r['calls'][i] for r in rows) for i in range(len(proposals))],
                supported=[sum(r['support'][i] for r in rows) for i in range(len(proposals))],
                nonprompt_supported=[sum(r['support'][i] for r in rest) for i in range(len(proposals))],
                sha256=hashlib.sha256(packed).hexdigest(), rows=rows)


if __name__ == '__main__':
    proposals = read_json(os.path.join(HERE, 'proposals.json'))
    train = dataset('train')[0]
    prompt_rows = list(train)[:3]
    program = program_blob(proposals)
    dictionary = fit_dictionary(train.values())
    result = dict(prompt_rows=prompt_rows, decoder_payload_bytes=len(program))
    for split in ('train', 'historical', 'fresh'):
        result[split] = evaluate(split, dictionary, proposals, program, prompt_rows)
        print(split, {k:v for k,v in result[split].items() if k != 'rows'}, flush=True)
        if split == 'train':
            result['retain_extension_by_training_net'] = result[split]['net_bits'] > 0
    with open(os.path.join(HERE, 'results.json'), 'w') as f:
        json.dump(result, f, separators=(',', ':'))
        f.write('\n')
