"""Compare frozen Stitch libraries across two lossless statement orderings."""
import argparse
import ast
import csv
import json
import os
from statistics import median
from collections import Counter, deque

import stitch_core as stitch

from bricknet_dsl import DATA, interpret
from evaluate_library import RESULTS
from paired_rules import pairs
from stitch_ordered import expand, load_rows, ordered, parse, program_text, read_text, render, sexpr

OUT = "results/stitch_order_ablation"


def local_order(text: str, graph: dict) -> tuple[list[str], list[int]]:
    lines = text.splitlines()
    n = len(graph["part_ids"])
    # (E, 4) int32: source node/port, destination node/port, in archive order.
    edges = graph["edge_idx"]
    incident = [[] for _ in range(n)]
    for index, (a, _, b, _) in enumerate(edges):
        incident[a].append((int(b), index))
        if a != b:
            incident[b].append((int(a), index))
    seen, emitted, placed = set(), set(), set()
    output, permutation = [], []
    for root in range(n):
        if root in seen:
            continue
        queue = deque([root])
        seen.add(root)
        while queue:
            node = queue.popleft()
            output.append(lines[node])
            placed.add(node)
            for neighbor in sorted({other for other, _ in incident[node]} - seen):
                seen.add(neighbor)
                queue.append(neighbor)
            for neighbor, index in incident[node]:
                if neighbor in placed and index not in emitted:
                    emitted.add(index)
                    output.append(lines[n + index])
                    permutation.append(index)
    assert sorted(permutation) == list(range(len(edges)))
    return output, permutation


def restore(text: str, metadata: str) -> str:
    parts, contacts = [], []
    for line in text.splitlines():
        (parts if line.startswith("part(") else contacts).append(line)
    parts.sort(key=lambda line: int(ast.literal_eval(ast.parse(line, mode="eval").body.args[0])[1:]))
    if metadata:
        positions = json.loads(metadata)
        assert sorted(positions) == list(range(len(contacts)))
        contacts = [line for _, line in sorted(zip(positions, contacts, strict=True))]
    return "\n".join(parts + contacts) + "\n"


def symbols(tree) -> int:
    # Each atom and each opening/closing delimiter occupies one vocabulary slot.
    return 1 if isinstance(tree, str) else 2 + sum(symbols(x) for x in tree)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", choices=["original", "local"])
    parser.add_argument("--reuse", action="store_true", help="Read the saved training-only library")
    args = parser.parse_args()
    local = args.order == "local"
    os.makedirs(OUT, exist_ok=True)
    prefix = os.path.join(OUT, args.order)
    with open(os.path.join(DATA, "part_names.json")) as f:
        stems = list(json.load(f))
    vocab = {s: i for i, s in enumerate(stems)}
    train = load_rows("train", list(range(80)), stems)
    def prepare(data):
        graphs, terms, texts = data
        if not local:
            return terms, [""] * len(terms)
        terms, metadata = [], []
        for text, graph in zip(texts, graphs, strict=True):
            lines, perm = local_order(text, graph)
            terms.append(ordered(lines))
            metadata.append("" if perm == sorted(perm) else json.dumps(perm, separators=(",", ":")) + "\n")
        return terms, metadata
    train_terms, train_meta = prepare(train)
    if not args.reuse:
        result = stitch.compress(train_terms, iterations=13, max_arity=3, threads=1,
                                 no_curried_bodies=True, no_curried_metavars=True)
        with open(prefix + ".json", "w") as f:
            json.dump([dict(name=a.name, body=a.body, arity=a.arity) for a in result.abstractions], f, indent=2)
    with open(prefix + ".json") as f:
        abstractions = [stitch.Abstraction(**entry) for entry in json.load(f)]
    definitions = "".join(f"def {a.name}({', '.join('arg'+str(i) for i in range(a.arity))}):\n"
                          f"    return {render(parse(a.body))}\n" for a in abstractions)
    print(definitions, flush=True)
    with open(prefix + ".lego", "w") as f:
        f.write(definitions)
    library = {fn.name: (len(fn.args.args), parse(sexpr(fn.body[0].value))) for fn in ast.parse(definitions).body}
    costs = {"text":len(definitions.encode()), "symbols":sum(2 + symbols(body) for _, body in library.values())}
    with open(os.path.join(RESULTS, "models.csv")) as f:
        ids = [int(r["val_row"]) for r in csv.DictReader(f)]
    val = load_rows("val", ids, stems)
    report = {}
    for split, data, (terms, meta) in (("train", train, (train_terms, train_meta)), ("val", val, prepare(val))):
        graphs, original_terms, texts = data
        rewritten = stitch.rewrite(terms, abstractions).rewritten
        scores = {unit: Counter() for unit in costs}
        spans = []
        contiguous = 0
        for graph, original, baseline, result, sidecar in zip(graphs, texts, original_terms, rewritten, meta, strict=True):
            output = program_text(parse(result))
            tree = read_text(output)
            expanded = program_text(expand(tree, library))
            for instances in pairs(expanded.splitlines()).values():
                for instance in instances:
                    width = max(instance.slots) - min(instance.slots) + 1
                    spans.append(width)
                    contiguous += width == len(instance.slots)
            full = restore(expanded, sidecar)
            assert full == original
            rebuilt = interpret(full, vocab)
            for field, expected in graph.items():
                actual = rebuilt[field]
                assert (actual.dtype, actual.shape, actual.tobytes()) == (expected.dtype, expected.shape, expected.tobytes())
            units = {"text": (len(original.encode()), len(output.encode()), len(sidecar.encode())),
                     "symbols": (symbols(parse(baseline)), symbols(tree), len(json.loads(sidecar))+2 if sidecar else 0)}
            for unit, (raw, compressed, overhead) in units.items():
                score = scores[unit]
                score["baseline"] += raw
                score["pre_metadata_program"] += min(raw, compressed)
                score["verified"] += 1
                use = compressed + overhead < raw
                score["shortened"] += int(use)
                score["program"] += compressed if use else raw
                score["metadata"] += overhead if use else 0
        for unit, score in scores.items():
            score["definitions"] = costs[unit]
            score["net"] = score["baseline"] - score["program"] - score["metadata"] - costs[unit]
        scores["paired_locality"] = dict(instances=len(spans), median_span=median(spans), contiguous=contiguous)
        report[split] = scores
    with open(prefix + "_scores.json", "w") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
