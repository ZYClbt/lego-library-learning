"""Bounded native fragment proposals and lossless scoring for the DreamCoder adapter."""
import ast
import csv
import json
import os
from collections import Counter, defaultdict

from bricknet_dsl import DATA, interpret
from evaluate_library import RESULTS
from stitch_ordered import expand, load_rows, parse, program_text, read_text, render, sexpr


def local_proposer():
    from dreamcoder.fragmentUtilities import proposeFragmentsFromProgram

    calls = 0

    def propose(frontiers, arity, CPUs):
        nonlocal calls
        calls += 1
        if calls > 3:
            return []
        # Use frequent complete statements as seeds. All scoring frontiers remain whole programs.
        counts = Counter()
        models = defaultdict(set)
        for row, frontier in enumerate(frontiers):
            for _, term in frontier.entries[0].program.walkUncurried():
                head, fields = term.applicationParse()
                if fields and head.isPrimitive and head.name.startswith(("part_", "connect_")):
                    counts[term] += 1
                    models[term].add(row)
        seeds = sorted(counts, key=lambda term: (-counts[term], str(term)))[:96]
        support, frequency = defaultdict(set), Counter()
        for seed in seeds:
            for fragment in proposeFragmentsFromProgram(seed, arity):
                head, fields = fragment.applicationParse()
                if not head.isPrimitive or len(fields) != len(head.tp.functionArguments()):
                    continue
                support[fragment].update(models[seed])
                frequency[fragment] += counts[seed]
        eligible = [f for f in frequency if len(support[f]) >= 2 and f.wellTyped()]
        candidates = sorted(eligible, key=lambda f: (-frequency[f], -len(support[f]), str(f)))[:2]
        print("Local proposal round", calls, "eligible", len(eligible), "shortlisted", list(map(str, candidates)), flush=True)
        return candidates
    return propose


def expression_tree(term, names, arity=0):
    head, fields = term.applicationParse()
    if head.isIndex:
        name = "#" + str(arity - 1 - head.i)
    elif head.isInvented:
        name = names[head]
    else:
        name = head.name
        if name.startswith(("connect_", "part_color")):
            name = name.split("_")[0]
        elif not fields and name != "nil":
            # A typed literal is ROLE_repr(value); role names may contain underscores.
            for role in ("rotation_value", "color_value", "flip_value", "yaw_value", "part_id",
                         "handle", "port", "family", "rot_value"):
                if name.startswith(role + "_"):
                    name = name[len(role)+1:]
                    break
    return (name, *(expression_tree(f, names, arity) for f in fields)) if fields else name


def evaluation_inputs(stems, train_path):
    import numpy as np
    from component_subset import arrays, get_graph, lines_for
    from large_structure_methods import ARCHIVE

    train_count = 80
    if train_path:
        with np.load(train_path) as source:
            train_count = len(source["node_ptr"]) - 1
    graphs, _, texts = load_rows("train", list(range(train_count)), stems, train_path)
    yield "train", graphs, texts

    if train_path and os.path.realpath(train_path) == os.path.realpath(ARCHIVE):
        with open("results/induced_graph_rules/summary.json") as source:
            rows = json.load(source)["heldout_rows"]
        archive = arrays("sft")
        graphs = [get_graph(archive, row) for row in rows]
        yield "val", graphs, ["".join(line + "\n" for line in lines_for(g, stems)) for g in graphs]
    else:
        with open(os.path.join(RESULTS, "models.csv")) as source:
            rows = [int(r["val_row"]) for r in csv.DictReader(source)]
        graphs, _, texts = load_rows("val", rows, stems)
        yield "val", graphs, texts


def evaluate_library(output: str, inventions: list, make_program, train_path=None) -> None:
    from dreamcoder.fragmentUtilities import RewriteFragments, defragment
    os.makedirs(output, exist_ok=True)
    names, workers, definitions = {}, [], []
    # Grammar retains introduction order, so dependencies can reference earlier inventions.
    for i, invention in enumerate(inventions):
        names[invention] = f"dc{i}"
        body, arity = invention.body, 0
        while body.isAbstraction:
            body, arity = body.body, arity + 1
        assert defragment(body) == invention
        workers.append(RewriteFragments(body))
        definitions.append(f"def dc{i}({', '.join(f'arg{j}' for j in range(arity))}):\n"
                           f"    return {render(expression_tree(body, names, arity))}\n")
    library = "".join(definitions)
    with open(os.path.join(output, "library.lego"), "w") as target:
        target.write(library)
    decoded = {fn.name: (len(fn.args.args), parse(sexpr(fn.body[0].value))) for fn in ast.parse(library).body}
    with open(os.path.join(DATA, "part_names.json")) as source:
        stems = list(json.load(source))
    vocab = {stem: i for i, stem in enumerate(stems)}
    report = {}
    for split, graphs, texts in evaluation_inputs(stems, train_path):
        raw, encoded, coverage = 0, 0, 0
        for graph, original in zip(graphs, texts, strict=True):
            term = make_program(original)
            for worker in workers:
                term = worker.rewrite(term)
            rewritten = program_text(expression_tree(term, names))
            expanded = program_text(expand(read_text(rewritten), decoded))
            assert expanded == original
            rebuilt = interpret(expanded, vocab)
            for field, expected in graph.items():
                actual = rebuilt[field]
                assert (actual.dtype, actual.shape, actual.tobytes()) == (expected.dtype, expected.shape, expected.tobytes())
            n, m = len(original.encode()), len(rewritten.encode())
            raw += n
            encoded += min(m, n)
            coverage += m < n
        report[split] = dict(verified=len(graphs), baseline=raw, programs=encoded, library=len(library.encode()),
                             shortened=coverage, net=raw-encoded-len(library.encode()))
        print(split, report[split], flush=True)
    with open(os.path.join(output, "summary.json"), "w") as target:
        json.dump(report, target, indent=2)
