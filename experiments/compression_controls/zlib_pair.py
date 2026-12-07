"""Apply identical DEFLATE settings to the two complete frozen DSL streams."""
import hashlib
import json
import os
import zlib

import numpy as np

from frozen import FOLDER, c, dataset, root_calls, upper_definitions, w
from streams import empty_header, exact, primitive_graph, read_json


def compressed_round_trip(data, calls, rules, helpers, definitions, roots, learned: bool) -> dict:
    writer = w.Writer()
    if learned:
        c.library(writer, rules, helpers)
        w.gamma(writer, len(definitions))
        for definition in definitions:
            c.production(writer, definition)
    else:
        empty_header(writer)
    library_bits = len(writer.data)
    w.gamma(writer, len(data))
    for row, graph in data.items():
        if learned:
            c.hierarchical_model(writer, rules, helpers, definitions, roots[row], graph, calls.get(row, ()))
        else:
            primitive_graph(writer, graph)

    # (ceil(B/8),) uint8 - the full big-endian stream with zero final padding.
    packed = np.packbits(np.frombuffer(writer.data, dtype=np.uint8)).tobytes()
    compressed = zlib.compress(packed, level=6)
    restored = zlib.decompress(compressed)
    assert restored == packed
    reader = w.Reader(np.unpackbits(np.frombuffer(restored, dtype=np.uint8)).tobytes())
    if learned:
        decoded_rules, decoded_helpers = c.library(reader, {}, {})
        decoded_defs = [c.production(reader) for _ in range(w.gamma(reader))]
        rebuilt = w.Writer()
        c.library(rebuilt, decoded_rules, decoded_helpers)
        w.gamma(rebuilt, len(decoded_defs))
        for definition in decoded_defs:
            c.production(rebuilt, definition)
        assert rebuilt.data == writer.data[:library_bits]
    else:
        empty_header(reader)
    assert w.gamma(reader) == len(data)
    for original in data.values():
        graph = (c.hierarchical_model(reader, decoded_rules, decoded_helpers, decoded_defs)
                 if learned else primitive_graph(reader))
        assert exact(graph) == exact(original)
    assert reader.pos == len(writer.data)
    return dict(bits=reader.pos, library_bits=library_bits, packed_bytes=len(packed),
                packed_sha256=hashlib.sha256(packed).hexdigest(), compressed_bytes=len(compressed),
                compressed_sha256=hashlib.sha256(compressed).hexdigest(), verified=len(data))


if __name__ == "__main__":
    result = {"zlib_version": zlib.ZLIB_RUNTIME_VERSION, "level": 6}
    definitions = upper_definitions()
    prior = read_json("experiments/server_baselines/zlib.json")
    for split, expected in [("historical", 1160874), ("fresh", 1242290)]:
        data, calls, rules, helpers = dataset(split)
        roots = root_calls(data, calls, definitions)
        pair = [compressed_round_trip(data, calls, rules, helpers, definitions, roots, use_library)
                for use_library in (False, True)]
        primitive, learned = pair
        assert primitive["bits"] == prior[split]["uncompressed_bits"]
        assert primitive["compressed_bytes"] * 8 == prior[split]["total"]
        assert learned["bits"] == expected and learned["library_bits"] == 9363
        result[split] = dict(primitive=primitive, learned=learned,
                             extra_bytes=primitive["compressed_bytes"] - learned["compressed_bytes"])
        print(split, result[split], flush=True)
    with open(os.path.join(FOLDER, "zlib_pair.json"), "w") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
