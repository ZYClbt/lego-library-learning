"""Measure motif availability and exact byte-optimal packing for the frozen paired library."""
import ast
import csv
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache

from bricknet_dsl import DATA, interpret
from evaluate_library import RESULTS
from learn_components import chars, expand
from paired_rules import OUT, fit_rule, pack, pairs
from stitch_ordered import load_rows
from subdue_library import index_program


def optimal(options):
    # Each call owns all three part declarations. Shared edges therefore imply shared parts.
    masks = [sum(1 << int(n[1:]) for n in nodes) for _, nodes in options]

    @lru_cache(None)
    def solve(indices):
        if not indices:
            return 0, ()
        counts = Counter(n for i in indices for n in options[i][1])
        vertex = max(counts, key=counts.get)
        bit = 1 << int(vertex[1:])
        best = solve(tuple(i for i in indices if not masks[i] & bit))
        for i in indices:
            if masks[i] & bit:
                gain, selected = solve(tuple(j for j in indices if not masks[i] & masks[j]))
                candidate = gain + options[i][0][0], (i,) + selected
                if candidate[0] > best[0]:
                    best = candidate
        return best

    return solve(tuple(range(len(options))))[1]


def main():
    with open(os.path.join(DATA, "part_names.json")) as source:
        stems = list(json.load(source))
    vocab = {s: i for i, s in enumerate(stems)}
    grouped, familiar, adjacent = defaultdict(list), set(), set()
    for text in load_rows("train", list(range(80)), stems)[2]:
        parts, edges = index_program(text)
        familiar.update(stem for _, stem, _ in parts.values())
        adjacent.update(tuple(sorted((parts[a][1], parts[b][1]))) for a, b, *_ in edges)
        for family, instances in pairs(text.splitlines()).items():
            grouped[family].extend(instances)
    with open(os.path.join(OUT, "paired.lego")) as source:
        library = source.read()
    definitions = {f.name: f for f in ast.parse(library).body}
    rules = {}
    for i, family in enumerate(sorted(grouped)):
        name = f"pair{i}"
        if name in definitions:
            rule = fit_rule(name, family, grouped[family])
            assert rule.definition in library
            rules[family] = rule
    assert len(rules) == len(definitions)
    with open(os.path.join(RESULTS, "models.csv")) as source:
        rows = [int(r["val_row"]) for r in csv.DictReader(source)]
    graphs, _, texts = load_rows("val", rows, stems)
    totals = Counter()
    for row, graph, text in zip(rows, graphs, texts, strict=True):
        lines = text.splitlines()
        options, novel_calls = [], set()
        present = novel_present = False
        for family, instances in pairs(lines).items():
            for instance in instances:
                present = True
                base, child = instance.values[0], instance.values[2]
                novel = {base, child} <= familiar and tuple(sorted((base, child))) not in adjacent
                novel_present |= novel
                totals["motifs"] += 1
                if family in rules:
                    option = rules[family].option(instance, lines)
                    if option and option[0] > 0:
                        options.append((option, instance.nodes))
                        if novel:
                            novel_calls.add(option[2])
        greedy, _ = pack([o for o, _ in options])
        totals["greedy_novel_models"] += any(c in novel_calls for _, c, _ in greedy)
        totals["greedy_gain"] += sum(g for _, _, g in greedy)
        selected = [options[i][0] for i in optimal(options)]
        occupied = {slot for _, _, _, slots in selected for slot in slots}
        rewritten = [c for _, _, c, _ in selected] + [s for i, s in enumerate(lines) if i not in occupied]
        actual = interpret(expand(rewritten, definitions), vocab)
        for field, expected in graph.items():
            a = actual[field]
            assert (a.shape, a.dtype, a.tobytes()) == (expected.shape, expected.dtype, expected.tobytes()), row
        gain = len(text.encode()) - sum(map(chars, rewritten))
        assert gain == sum(g for g, _, _, _ in selected)
        totals.update(dict(verified=1, eligible=present, novel_eligible=novel_present,
                           covered=bool(selected), exact_gain=gain, baseline=len(text.encode())))
    for key in ("greedy_gain", "exact_gain"):
        totals[key] -= len(library.encode())
    print(dict(totals))


if __name__ == "__main__":
    main()
