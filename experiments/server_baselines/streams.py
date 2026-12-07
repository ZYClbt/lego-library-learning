"""Shared exact primitive stream, compression and reconstruction measurements."""
import json
import os
import struct
import sys
import zlib

import numpy as np

from cohorts import OUTPUT, ROOT, graphs, read_json, split_rows

sys.path.insert(0, os.path.join(ROOT, "experiments", "dsl_bits"))
import wire as w

STEMS = list(read_json("data/bricknet/part_names.json"))
w.catalog_setup(len(STEMS))


def exact(graph: tuple) -> tuple:
    nodes, edges = graph
    return nodes, [(a, p, b, q, k, struct.pack(">dddd", y, *rot), flip)
                   for a, p, b, q, k, y, flip, rot in edges]


def raw_part(stream, node=(0, 0)) -> tuple:
    return w.typed(stream, "stem", node[0]), w.gamma(stream, node[1])


def primitive_graph(stream, graph=((), ())) -> tuple:
    nodes, edges = graph
    node_count = w.gamma(stream, len(nodes))
    edge_count = w.gamma(stream, len(edges))
    restored_nodes = []
    for i in range(node_count):
        assert stream.code(0, 1) == 0
        restored_nodes.append(raw_part(stream, nodes[i] if nodes else (0, 0)))
    return restored_nodes, [w.primitive_edge(stream, node_count, edges[i] if edges else None)
                            for i in range(edge_count)]


def measure(split: str, header, body, compress: bool = False) -> dict:
    records = [w.graph_fields(g) for g in graphs(split)]
    writer = w.Writer()
    library = header(writer)
    definition_bits = len(writer.data)
    w.gamma(writer, len(records))
    for row, graph in zip(split_rows()[split], records, strict=True):
        body(writer, library, graph, row)
    bit_length = len(writer.data)
    payload = writer.data
    if compress:
        # (ceil(B/8),) uint8 - big-endian packed primitive stream, zero-padded.
        packed = np.packbits(np.frombuffer(payload, dtype=np.uint8)).tobytes()
        compressed = zlib.compress(packed, level=6)
        restored = zlib.decompress(compressed)
        assert restored == packed
        payload = np.unpackbits(np.frombuffer(restored, dtype=np.uint8)).tobytes()
    reader = w.Reader(payload)
    decoded_library = header(reader)
    assert w.gamma(reader) == len(records)
    for expected in records:
        assert exact(body(reader, decoded_library, ((), ()), None)) == exact(expected)
    assert reader.pos == bit_length
    return dict(total=len(compressed)*8 if compress else bit_length, uncompressed_bits=bit_length,
                library_bits_before_compression=definition_bits, verified=len(records))


def empty_header(stream):
    rules = w.gamma(stream, 0)
    helpers = w.gamma(stream, 0)
    assert rules == helpers == 0


def save(name: str, data: dict) -> None:
    path = os.path.join(OUTPUT, name + ".json")
    temp = path + ".tmp"
    with open(temp, "w") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
    os.replace(temp, path)


if __name__ == "__main__":
    result = {}
    for split, expected in [("historical", 1325820), ("fresh", 1413866)]:
        metric = measure(split, empty_header, lambda stream, lib, graph, row: primitive_graph(stream, graph), True)
        assert metric["uncompressed_bits"] == expected
        result[split] = metric
    save("zlib", result)
