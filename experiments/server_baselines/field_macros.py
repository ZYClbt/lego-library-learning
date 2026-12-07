"""Charge and decode the actual typed field inventions of the frozen Stitch library."""
import ast
import itertools
import struct
from collections import Counter

from cohorts import graphs
from streams import measure, save, w

FIELDS = ("color", "yaw", "flip", "rot")
ZERO_ROT = bytes(24)
LIBRARY = "results/large_methods/stitch/library.lego"


def literal(stream, field: str, value):
    if field == "color":
        return w.gamma(stream, value)
    if field == "flip":
        return bool(stream.code(int(value), 1))
    if field == "yaw":
        return struct.pack(">d", w.real(stream, struct.unpack(">d", value)[0]))
    if stream.code(int(value != ZERO_ROT), 1):
        rotation = struct.unpack(">ddd", value)
        return struct.pack(">ddd", *(w.real(stream, v) for v in rotation))
    return ZERO_ROT


def empty(field: str):
    return {"color": 0, "flip": False, "yaw": bytes(8), "rot": ZERO_ROT}[field]


def field_value(stream, library, field, value):
    entries = library[field]
    if entries and stream.code(int(value in entries), 1):
        ordinal = entries.index(value) if isinstance(stream, w.Writer) else 0
        return entries[stream.code(ordinal, w.width(len(entries)))]
    return literal(stream, field, value)


def make_header(selected):
    def header(stream):
        library = {}
        for field in FIELDS:
            entries = selected[field] if isinstance(stream, w.Writer) else ()
            count = w.gamma(stream, len(entries))
            library[field] = tuple(literal(stream, field, entries[i] if entries else empty(field))
                                   for i in range(count))
        return library
    return header


def field_graph(stream, library, graph, row):
    nodes, edges = graph
    n = w.gamma(stream, len(nodes))
    edge_count = w.gamma(stream, len(edges))
    restored_nodes, restored_edges = [], []
    for i in range(n):
        stem, color = nodes[i] if nodes else (0, 0)
        assert stream.code(0, 1) == 0
        restored_nodes.append((w.typed(stream, "stem", stem), field_value(stream, library, "color", color)))
    for i in range(edge_count):
        a, p, b, q, kind, yaw, flip, rot = edges[i] if edges else (0, 0, 0, 0, 0, 0., False, (0.,)*3)
        a = stream.code(a, w.width(n))
        p = w.gamma(stream, p)
        b = stream.code(b, w.width(n))
        q = w.gamma(stream, q)
        kind = stream.code(kind, 3)
        yaw, = struct.unpack(">d", field_value(stream, library, "yaw", struct.pack(">d", yaw)))
        flip = field_value(stream, library, "flip", flip)
        rot = struct.unpack(">ddd", field_value(stream, library, "rot", struct.pack(">ddd", *rot)))
        restored_edges.append((a, p, b, q, kind, yaw, flip, rot))
    return restored_nodes, restored_edges


def candidates(path: str) -> dict:
    entries = {field: [] for field in FIELDS}
    with open(path) as source:
        functions = ast.parse(source.read()).body
    for fn in functions:
        assert not fn.args.args and len(fn.body) == 1 and isinstance(fn.body[0], ast.Return)
        expr = fn.body[0].value
        field = expr.func.id
        value = ast.literal_eval(expr.args[0])
        if field == "yaw":
            value = struct.pack(">d", value)
        elif field == "rot":
            value = struct.pack(">ddd", *value)
        entries[field].append(value)
    return entries


def training_selection(entries: dict) -> dict:
    counts = {field: Counter() for field in FIELDS}
    for graph in graphs("train"):
        nodes, edges = w.graph_fields(graph)
        counts["color"].update(c for _, c in nodes)
        for *_, yaw, flip, rot in edges:
            counts["yaw"][struct.pack(">d", yaw)] += 1
            counts["flip"][flip] += 1
            counts["rot"][struct.pack(">ddd", *rot)] += 1
    selected = {}
    for field, values in entries.items():
        lengths = {}
        for value in counts[field].keys() | set(values):
            stream = w.Writer()
            literal(stream, field, value)
            lengths[value] = len(stream.data)

        def cost(subset):
            # A populated field dictionary adds one escape/reference flag at every occurrence.
            total = w.bits(len(subset)) + sum(lengths[v] for v in subset)
            if subset:
                total += sum(counts[field].values())
                total += sum(counts[field][v] * (w.width(len(subset)) - lengths[v]) for v in subset)
            return total

        subsets = itertools.chain.from_iterable(itertools.combinations(values, n) for n in range(len(values)+1))
        selected[field] = min(subsets, key=cost)
    return selected


def score(name: str, path: str) -> None:
    entries = candidates(path)
    chosen = training_selection(entries)
    result = {}
    for mode, library in [("all_frozen", entries), ("train_bit_selected", chosen)]:
        result[mode] = {split: measure(split, make_header(library), field_graph)
                        for split in ("historical", "fresh")}
        result[mode]["definitions"] = {field: [x.hex() if isinstance(x, bytes) else x for x in vs]
                                       for field, vs in library.items()}
    save(name, result)


if __name__ == "__main__":
    score("stitch", LIBRARY)
