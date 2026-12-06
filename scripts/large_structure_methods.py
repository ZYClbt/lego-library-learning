"""Retrain graph baselines on the 80 larger models and audit actual fixed signatures."""
import argparse
import ast
import itertools
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

from bricknet_dsl import DATA, interpret
from component_subset import arrays, get_graph, lines_for
from larger_components import adjacency, canonical, survey
from cohort_gallery import discover, find_witness
from learn_components import Match, mine, generalize, choose, chars, expand
from evaluate_library import Template, opportunities
from paired_rules import pairs, fit_rule, options_for, pack
from subdue_library import candidates, index_program, training_graph, translate

OUT = "results/large_methods"
ARCHIVE = os.path.join(DATA, "component_subset_large/graphs.npz")


def save(name, obj):
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(obj, f, indent=2)


def run(mode, upstream, archive_path=ARCHIVE):
    with np.load(archive_path) as data:
        archive = dict(data)
    graphs = [get_graph(archive, i) for i in range(len(archive["node_ptr"]) - 1)]
    with open(os.path.join(DATA, "part_names.json")) as f:
        stems = list(json.load(f))
    if mode == "transfer":
        with open("results/cohort_gallery/cohorts.json") as src:
            rows = json.load(src)["large"]["rows"]
        with open(os.path.join(OUT, "large_functions.json")) as src:
            hits = json.load(src)
        full = arrays("sft")
        sizes = np.diff(full["node_ptr"])
        edges = np.diff(full["edge_ptr"])
        studs = np.diff(np.r_[0, np.cumsum(full["edge_kind"] <= 1)][full["edge_ptr"]])
        pool = set(
            np.flatnonzero(
                (sizes >= 60) & (sizes <= 120) & (edges > 0) & (5 * studs >= 4 * edges)
            ).tolist()
        )
        outside = sorted(pool - set(rows))
        checked = {}
        for name, examples in hits.items():
            row, nodes = next(iter(examples.items()))
            if len(nodes) != 16:
                continue
            key = canonical(
                [int(n[1:]) for n in nodes], *adjacency(graphs[rows.index(int(row))])
            )
            required = Counter(key[0])
            witnesses = {}
            for r in outside:
                graph = get_graph(full, r)
                if required <= Counter(graph["part_ids"].tolist()):
                    match = find_witness(key, *adjacency(graph))
                    if match is not None:
                        witnesses[r] = match
            checked[name] = witnesses
        save("transfer", dict(outside_models=len(outside), witnesses=checked))
        return
    if mode == "exact":
        stats = survey(
            archive, range(len(graphs)), stems, max_size=6, support_details=True
        )
        save(
            "exact_counts",
            {
                size: {k: v for k, v in item.items() if k != "examples"}
                for size, item in stats.items()
            },
        )
        return
    vocab = {s: i for i, s in enumerate(stems)}
    programs = [lines_for(g, stems) for g in graphs]
    indices = [adjacency(g) for g in graphs]

    def signature(row, nodes):
        return canonical(tuple(int(n[1:]) for n in nodes), *indices[row])

    def report(name, library, calls):
        defs = {f.name: f for f in ast.parse(library).body}
        keys = defaultdict(set)
        gross_by_name = Counter()
        calls_by_name = defaultdict(dict)
        net = -len(library.encode())
        for row, (lines, batch) in enumerate(zip(programs, calls)):
            occupied = set()
            encoded = []
            for call in batch:
                expr = ast.parse(call, mode="eval").body
                slots = ast.literal_eval(expr.keywords[-1].value)
                assert occupied.isdisjoint(slots)
                gross_by_name[expr.func.id] += sum(
                    chars(lines[i]) for i in slots
                ) - chars(call)
                occupied.update(slots)
                handles = [
                    ast.literal_eval(ast.parse(lines[s], mode="eval").body.args[0])
                    for s in slots
                    if lines[s].startswith("part(")
                ]
                if len(handles) >= 2:
                    key = signature(row, handles)
                    calls_by_name[expr.func.id].setdefault(row, handles)
                    if len({v for v in key[0]}) >= 2:
                        all_stud = all(() not in edges for _, _, edges in key[1])
                        explicit = sum(lines[s].startswith("connect(") for s in slots)
                        if all_stud and explicit == sum(len(e) for _, _, e in key[1]):
                            keys[key].add(row)
                encoded.append(call)
            encoded.extend(line for i, line in enumerate(lines) if i not in occupied)
            rebuilt = interpret(expand(encoded, defs), vocab)
            assert all(
                (v.shape, v.dtype, v.tobytes())
                == (rebuilt[k].shape, rebuilt[k].dtype, rebuilt[k].tobytes())
                for k, v in graphs[row].items()
            )
            net += sum(map(chars, lines)) - sum(map(chars, encoded))
        with open(os.path.join(OUT, name + ".lego"), "w") as f:
            f.write(library)
        summary = dict(
            functions=len(defs),
            calls=sum(map(len, calls)),
            models=sum(bool(b) for b in calls),
            verified=len(calls),
            net_bytes=net,
            distinct_mixed_signatures_used_in_two_models=dict(
                Counter(len(k[0]) for k, v in keys.items() if len(v) >= 2)
            ),
        )
        if name == "graph_prefix" and archive_path == ARCHIVE:
            with open("results/cohort_gallery/cohorts.json") as src:
                original = json.load(src)["large"]
            per_function = {}
            for n, hits in calls_by_name.items():
                nodes = next(iter(hits.values()))
                if len(nodes) != 16:
                    continue
                row = next(iter(hits))
                key = signature(row, nodes)
                definition = ast.get_source_segment(library, defs[n]) + "\n"
                gallery_matches = []
                for letter, ex in zip("ABC", original["examples"]):
                    source, h = next(iter(ex["witnesses"].items()))
                    i = original["rows"].index(int(source))
                    if canonical(h, *indices[i]) == key:
                        gallery_matches.append(letter)
                per_function[n] = dict(
                    net_bytes=gross_by_name[n] - len(definition.encode()),
                    part_types=len(set(key[0])),
                    contacts=sum(len(e) for _, _, e in key[1]),
                    gallery_matches=gallery_matches,
                )
            save("sixteen_brick_functions", per_function)
            save(
                "large_functions",
                {
                    n: {original["rows"][r]: handles for r, handles in hits.items()}
                    for n, hits in calls_by_name.items()
                    if len(next(iter(hits.values()))) >= 7
                },
            )
        save(name, summary)
        print(name, summary, flush=True)

    if mode == "graph-prefix":
        # Charge definitions, literal values, positional slots, and calls using the same selector as fixed motifs.
        def select(proposals):
            if archive_path == ARCHIVE:
                with open("results/cohort_gallery/cohorts.json") as src:
                    source_rows = json.load(src)["large"]["rows"]
                contexts = Counter(
                    tuple(sorted(source_rows[r] for r in hits))
                    for key, hits in proposals.items()
                    if len(key[0]) == 16
                )
                save(
                    "sixteen_candidate_contexts",
                    [
                        dict(model_rows=rows, signatures=count)
                        for rows, count in contexts.most_common()
                    ],
                )
            macros = []
            for key, witnesses in sorted(proposals.items()):
                matches = []
                for row, nodes in sorted(witnesses.items()):
                    g = graphs[row]
                    _, order = canonical(nodes, *indices[row], return_order=True)
                    local = {node: i for i, node in enumerate(order)}
                    contacts = sorted(
                        (local[a], pa, local[b], pb, j)
                        for j, (a, pa, b, pb) in enumerate(g["edge_idx"])
                        if a in local and b in local
                    )
                    slots = tuple(order) + tuple(
                        len(g["part_ids"]) + c[-1] for c in contacts
                    )
                    values = tuple(int(g["colors"][n]) for n in order) + tuple(
                        float(g["edge_yaw"][c[-1]]) for c in contacts
                    )
                    candidate = (
                        tuple(stems[i] for i in key[0]),
                        tuple((a, pa, b, pb, 0) for a, pa, b, pb, j in contacts),
                    )
                    if matches:
                        assert candidate == sig
                    sig = candidate
                    matches.append(
                        Match(row, tuple(f"p{n}" for n in order), slots, values)
                    )
                macros.append(generalize(f"g{len(macros):02}", sig, matches))
            selected, uses, _ = choose(macros, programs)
            lib = "".join(m.definition for m in macros if m.name in selected)
            report("graph_prefix", lib, [uses[i] for i in range(len(graphs))])

        discover(archive, range(len(graphs)), stems, on_candidates=select)
        return
    if mode == "subdue":
        sys.path.insert(0, upstream)
        import Graph, Parameters, Subdue

        indexed = [index_program("\n".join(lines)) for lines in programs]
        graph = Graph.Graph()
        graph.load_from_json(training_graph(indexed))
        p = Parameters.Parameters()
        p.numBest, p.limit, p.maxSize = 13, len(graph.edges) // 2, 4
        templates = [
            translate(t, f"sg{i}")
            for i, t in enumerate(Subdue.DiscoverPatterns(p, graph))
        ]
        calls = []
        for model, lines in zip(indexed, programs):
            opts = [
                (sum(chars(lines[i]) for i in slots) - chars(call), t[0], call, slots)
                for t in templates
                for slots, call in candidates(model, t)
            ]
            calls.append([c for _, c, _ in pack(opts)[0]])
        report(mode, "".join(t[-1] for t in templates), calls)
        return
    groups = defaultdict(list)
    for row, lines in enumerate(programs):
        mine(row, lines, groups)
    keys = sorted(k for k, ms in groups.items() if len({m.model for m in ms}) >= 2)
    macros = [generalize(f"m{i:02}", k, groups[k]) for i, k in enumerate(keys)]
    names, uses, _ = choose(macros, programs)
    library = "".join(m.definition for m in macros if m.name in names)
    report("fixed", library, [uses[i] for i in range(len(graphs))])
    # All mixed connected stud triples are either open chains or closed triangles.
    chains = sum(len(k[0]) == 3 and len(set(k[0])) >= 2 for k in keys)
    triangles = defaultdict(set)
    for row, (labels, adj) in enumerate(indices):
        for a, neighbors in enumerate(adj):
            for b, c in itertools.combinations(
                sorted(n for n in neighbors if n > a), 2
            ):
                if c in adj[b] and len({labels[a], labels[b], labels[c]}) >= 2:
                    k = canonical((a, b, c), labels, adj)
                    if all(() not in e for _, _, e in k[1]):
                        triangles[k].add(row)
    save(
        "census",
        dict(
            mixed_pairs=sum(len(k[0]) == 2 and len(set(k[0])) >= 2 for k in keys),
            mixed_open_triples=chains,
            mixed_triangles=sum(len(v) >= 2 for v in triangles.values()),
        ),
    )
    fixed = [Template.parse(fn) for fn in ast.parse(library).body]
    matches = [pairs(lines) for lines in programs]
    families = sorted(
        {k for d in matches for k in d if sum(k in m for m in matches) >= 2}
    )
    rules = [
        fit_rule(f"pair{i}", k, [x for m in matches for x in m.get(k, [])])
        for i, k in enumerate(families)
    ]
    current = [opportunities(lines, fixed) for lines in programs]
    rule_opts = {
        r.name: [options_for(r, m, l) for m, l in zip(matches, programs)] for r in rules
    }

    def gross(opts):
        return sum(g for _, _, g in pack(opts)[0])

    selected = []
    while rules:
        prev = sum(map(gross, current))
        gains = [
            sum(gross(o + s) for o, s in zip(current, rule_opts[r.name]))
            - prev
            - len(r.definition.encode())
            for r in rules
        ]
        if max(gains) <= 0:
            break
        best = rules.pop(gains.index(max(gains)))
        selected.append(best)
        for o, s in zip(current, rule_opts[best.name]):
            o.extend(s)
    paired = "".join(r.definition for r in selected)
    standalone = [
        [x for r in selected for x in rule_opts[r.name][i]] for i in range(len(graphs))
    ]
    report("paired", paired, [[c for _, c, _ in pack(o)[0]] for o in standalone])
    report(
        "combined", library + paired, [[c for _, c, _ in pack(o)[0]] for o in current]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "method",
        choices=["fixed-paired", "subdue", "graph-prefix", "exact", "transfer"],
    )
    parser.add_argument("--upstream", help="Pinned SUBDUE src directory")
    parser.add_argument("--archive", default=ARCHIVE)
    parser.add_argument("--output", default=OUT)
    args = parser.parse_args()
    OUT = args.output
    os.makedirs(OUT, exist_ok=True)
    run(args.method, args.upstream, args.archive)
