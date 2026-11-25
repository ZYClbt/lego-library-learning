"""Discover exact attributed motifs with upstream SUBDUE and evaluate frozen DSL macros."""
import argparse
import ast
import csv
import itertools
import json
import os
import sys
import time
from collections import defaultdict

from bricknet_dsl import DATA, interpret
from evaluate_library import RESULTS
from learn_components import arguments, expand, chars
from stitch_ordered import load_rows


def index_program(text: str) -> tuple:
    parts, contacts = {}, defaultdict(list)
    for slot, line in enumerate(text.splitlines()):
        op, args, kwargs = arguments(line)
        if op == "part":
            handle, stem = args
            parts[handle] = (slot, stem, kwargs["color"])
        else:
            a, pa, b, pb, kind = args
            # Literal spelling distinguishes negative zero and retains optional fields.
            contacts[a, b, pa, pb, kind, repr(kwargs)].append(slot)
    return parts, contacts


def training_graph(models: list) -> list:
    records = []
    for row, (parts, contacts) in enumerate(models):
        for handle, (_, stem, color) in parts.items():
            records.append({"vertex": {"id": f"{row}:{handle}", "attributes": {"stem": stem, "color": color}}})
        for (a, b, *fields), slots in contacts.items():
            for slot in slots:
                records.append({"edge": {"id": f"{row}:{slot}", "source": f"{row}:{a}",
                                         "target": f"{row}:{b}", "directed": "true",
                                         "attributes": {"fields": repr(tuple(fields))}}})
    return records


def translate(pattern, name: str) -> tuple:
    vertices = list(pattern.definition.vertices.values())
    labels = [(v.attributes["stem"], v.attributes["color"]) for v in vertices]
    edges = [(vertices.index(e.source), vertices.index(e.target), *ast.literal_eval(e.attributes["fields"]))
             for e in pattern.definition.edges.values()]
    handles = [f"n{i}" for i in range(len(labels))]
    lines = [f"part({n}, {stem!r}, color={color})" for n, (stem, color) in zip(handles, labels)]
    for a, b, pa, pb, kind, kw in edges:
        suffix = "".join(f", {k}={v!r}" for k, v in ast.literal_eval(kw).items())
        lines.append(f"connect({handles[a]}, {pa}, {handles[b]}, {pb}, {kind!r}{suffix})")
    definition = f"def {name}({', '.join(handles)}):\n" + "".join(f"    {line}\n" for line in lines)
    return name, labels, edges, definition


def candidates(model: tuple, template: tuple):
    parts, contacts = model
    name, labels, edges, _ = template
    by_label = defaultdict(list)
    for n, (_, stem, color) in parts.items():
        by_label[stem, color].append(n)
    for nodes in itertools.product(*(by_label[label] for label in labels)):
        if len(set(nodes)) != len(nodes):
            continue
        edge_slots = [contacts.get((nodes[a], nodes[b], *fields), ()) for a, b, *fields in edges]
        for chosen in itertools.product(*edge_slots):
            if len(set(chosen)) == len(chosen):
                slots = tuple(parts[n][0] for n in nodes) + chosen
                yield slots, f"{name}({', '.join(map(repr, nodes))}, slots={slots!r})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_src", help="src directory of holderlb/Subdue")
    args = parser.parse_args()
    sys.path.insert(0, os.path.abspath(args.upstream_src))
    import Graph
    import Parameters
    import Subdue

    with open(os.path.join(DATA, "part_names.json")) as source:
        stems = list(json.load(source))
    vocab = {stem: i for i, stem in enumerate(stems)}
    train = load_rows("train", list(range(80)), stems)
    graph = Graph.Graph()
    graph.load_from_json(training_graph([index_program(text) for text in train[2]]))
    params = Parameters.Parameters()
    params.numBest, params.limit, params.maxSize = 13, len(graph.edges) // 2, 4
    print("Edge count:", len(graph.edges), "search limit:", params.limit)
    start = time.monotonic()
    patterns = Subdue.DiscoverPatterns(params, graph)
    templates = [translate(p, f"sg{i}") for i, p in enumerate(patterns)]
    print("Discovery seconds:", round(time.monotonic() - start, 2))
    library = "".join(t[-1] for t in templates)
    print(library)
    definitions = {fn.name: fn for fn in ast.parse(library).body}
    with open(os.path.join(RESULTS, "models.csv")) as source:
        val_ids = [int(row["val_row"]) for row in csv.DictReader(source)]
    for split, (graphs, _, texts) in [("train", train), ("val", load_rows("val", val_ids, stems))]:
        total, covered, raw, matched = 0, 0, 0, 0
        used = set()
        for original, graph in zip(texts, graphs, strict=True):
            model, lines = index_program(original), original.splitlines()
            offers = []
            has_match = False
            for template in templates:
                for slots, call in candidates(model, template):
                    has_match = True
                    gain = sum(chars(lines[s]) for s in slots) - chars(call)
                    if gain > 0:
                        offers.append((-gain, slots, call))
            matched += has_match
            occupied, calls = set(), []
            for _, slots, call in sorted(offers):
                if occupied.isdisjoint(slots):
                    calls.append(call)
                    used.add(call.split("(")[0])
                    occupied.update(slots)
            encoded = calls + [line for slot, line in enumerate(lines) if slot not in occupied]
            rebuilt = interpret(expand(encoded, definitions), vocab)
            for field, expected in graph.items():
                actual = rebuilt[field]
                assert (actual.dtype, actual.shape, actual.tobytes()) == (expected.dtype, expected.shape, expected.tobytes())
            size = sum(map(chars, encoded))
            covered += size < len(original.encode())
            raw += len(original.encode())
            total += size
        print(split, "verified", len(graphs), "matched", matched, "covered", covered, "baseline", raw, "programs", total,
              "definitions", len(library.encode()), "net", raw-total-len(library.encode()), "used", sorted(used))


if __name__ == "__main__":
    main()
