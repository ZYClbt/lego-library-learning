"""Audit frozen SUBDUE calls for induced connectivity and charge the full structural library."""
import ast
import json
from collections import Counter
from pathlib import Path

from component_subset import lines_for
from learn_components import chars, expand
from method_matrix import datasets, subdue_template, verify
from paired_rules import pack
from subdue_library import candidates, index_program


def audit(size, stems):
    path = (
        "results/component_metric/small_subdue.lego"
        if size == "small"
        else "results/large_methods/subdue.lego"
    )
    source = Path(path).read_text()
    definitions = {fn.name: fn for fn in ast.parse(source).body}
    templates = [subdue_template(fn) for fn in definitions.values()]
    for _, labels, edges, _ in templates:
        reached = {0}
        for _ in labels:
            for a, b, *_ in edges:
                if a in reached or b in reached:
                    reached.update((a, b))
        assert len(labels) >= 2 and len(reached) == len(labels)
    result = {}
    vocab = {s: i for i, s in enumerate(stems)}
    for split, graphs in zip(("train", "heldout"), datasets(size)):
        counts = Counter()
        used = Counter()
        witnessed = set()
        for graph in graphs:
            lines = lines_for(graph, stems)
            indexed = index_program("\n".join(lines))
            part_count = len(graph["part_ids"])
            ends = graph["edge_idx"][:, [0, 2]].tolist()
            options = []
            for template in templates:
                name, labels, *_ = template
                for slots, call in candidates(indexed, template):
                    counts["candidate_occurrences"] += 1
                    nodes = set(slots[: len(labels)])
                    internal = {
                        part_count + i
                        for i, (a, b) in enumerate(ends)
                        if a in nodes and b in nodes
                    }
                    if internal != set(slots[len(labels) :]):
                        continue
                    witnessed.add(name)
                    counts["complete_occurrences"] += 1
                    options.append(
                        (
                            sum(chars(lines[i]) for i in slots) - chars(call),
                            name,
                            call,
                            slots,
                        )
                    )
            calls, occupied = pack(options)
            encoded = [call for _, call, _ in calls] + [
                s for i, s in enumerate(lines) if i not in occupied
            ]
            verify(graph, expand(encoded, definitions), vocab)
            used.update(name for name, _, _ in calls)
            counts["covered"] += bool(calls)
            counts["verified"] += 1
            counts["baseline"] += sum(map(chars, lines))
            counts["gross"] += sum(map(chars, lines)) - sum(map(chars, encoded))
        result[split] = dict(
            counts,
            used=used,
            witnessed=sorted(witnessed),
            library=len(source.encode()),
            net=counts["gross"] - len(source.encode()),
            functions=len(templates),
        )
    return result


if __name__ == "__main__":
    stems = list(json.loads(Path("data/bricknet/part_names.json").read_text()))
    results = {size: audit(size, stems) for size in ("small", "large")}
    Path("results/component_metric/subdue.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
