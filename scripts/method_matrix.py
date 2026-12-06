"""Complete the frozen small and large cohort comparisons using the original learners."""
import argparse
import ast
import csv
import json
import os
from collections import Counter

import numpy as np

import induce_graph_rules as induction
import iterative_components as hierarchy
from bricknet_dsl import DATA, interpret
from component_subset import arrays, get_graph, lines_for
from evaluate_library import Template, opportunities
from large_structure_methods import OUT as LARGE
from learn_components import chars, expand
from nested_components import index_components, learn
from paired_rules import fit_rule, options_for, pack, pairs
from subdue_library import candidates, index_program

OUT = "results/method_matrix"


def read(path):
    with open(path) as source:
        return source.read()


def save(name, value):
    with open(os.path.join(OUT, name + ".json"), "w") as dest:
        json.dump(value, dest, indent=2)


def datasets(size):
    if size == "large":
        data = arrays("sft")
        train = json.loads(read("results/cohort_gallery/cohorts.json"))["large"]["rows"]
        test = json.loads(read("results/induced_graph_rules/summary.json"))[
            "heldout_rows"
        ]
        return [[get_graph(data, r) for r in rows] for rows in (train, test)]
    with np.load(os.path.join(DATA, "pilot/graphs.npz")) as src:
        data = dict(src)
    val = arrays("val")
    with open(os.path.join(DATA, "val_programs/models.csv")) as f:
        rows = [int(r["val_row"]) for r in csv.DictReader(f)]
    return [get_graph(data, r) for r in range(80)], [get_graph(val, r) for r in rows]


def run_induced(size, splits, stems):
    rows = [range(len(graphs)) for graphs in splits]
    if size == "large":
        rows = [
            json.loads(read("results/cohort_gallery/cohorts.json"))["large"]["rows"],
            json.loads(read("results/induced_graph_rules/summary.json"))[
                "heldout_rows"
            ],
        ]
    records = [
        induction.load_records(graphs, ids, stems) for graphs, ids in zip(splits, rows)
    ]
    proposals = induction.propose(records[0][0])
    opts = induction.offers(proposals, records[0][0])
    results = {}
    for name, selector in (
        ("forward", induction.select),
        ("packed", induction.prune_after_packing),
    ):
        rules, calls = selector(proposals, opts)
        library = "".join(r.body for r in rules)
        if size == "small":
            with open(
                os.path.join(OUT, "small_induced_" + name + ".lego"), "w"
            ) as dest:
                dest.write(library)
        elif name == "packed":
            assert library == read("results/induced_graph_rules/library.lego")
        result = dict(
            functions=len(rules),
            library_bytes=len(library.encode()),
            paired=sum(induction.paired_probe(r) is not None for r in rules),
        )
        for i, (graphs, (groups, programs)) in enumerate(zip(splits, records)):
            if i:
                calls = induction.global_pack(rules, induction.offers(rules, groups))
            result[("train", "heldout")[i]] = induction.audit(
                graphs, rows[i], programs, rules, calls, stems
            )
        by_size = Counter()
        for rule in rules:
            by_size[rule.topology[0]] -= len(rule.body.encode())
        for gain, call, occurrence in calls:
            by_size[len(occurrence.nodes)] += gain
        assert sum(by_size.values()) == result["heldout"]["net_bytes"]
        result["heldout_net_by_bricks"] = by_size
        results[name] = result
    save(size + "_induced", results)


def verify(graph, text, vocab):
    decoded = interpret(text, vocab)
    assert all(
        (v.dtype, v.shape, v.tobytes())
        == (decoded[k].dtype, decoded[k].shape, decoded[k].tobytes())
        for k, v in graph.items()
    )


def subdue_template(fn):
    nodes = [a.arg for a in fn.args.args]
    labels, edges = [], []
    for stmt in fn.body:
        call = stmt.value
        args = call.args
        kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
        if call.func.id == "part":
            labels.append((ast.literal_eval(args[1]), kw["color"]))
        else:
            a, p, b, q, k = args
            edges.append(
                (
                    nodes.index(a.id),
                    nodes.index(b.id),
                    ast.literal_eval(p),
                    ast.literal_eval(q),
                    ast.literal_eval(k),
                    repr(kw),
                )
            )
    return fn.name, labels, edges, None


def large_frozen(splits, stems):
    train, test = splits
    sources = {
        k: read(f"{LARGE}/{k}.lego") for k in ("fixed", "paired", "combined", "subdue")
    }
    defs = {
        k: {fn.name: fn for fn in ast.parse(text).body} for k, text in sources.items()
    }
    fixed = [Template.parse(fn) for fn in defs["fixed"].values()]
    train_pairs = [pairs(lines_for(g, stems)) for g in train]
    families = sorted(
        {
            f
            for groups in train_pairs
            for f in groups
            if sum(f in m for m in train_pairs) >= 2
        }
    )
    rules = [
        fit_rule(f"pair{i}", f, [x for m in train_pairs for x in m.get(f, [])])
        for i, f in enumerate(families)
        if f"pair{i}" in defs["paired"]
    ]
    assert all(r.definition in sources["paired"] for r in rules) and len(rules) == len(
        defs["paired"]
    )
    templates = [subdue_template(fn) for fn in defs["subdue"].values()]
    result = {
        k: dict(covered=0, calls=0, net_bytes=-len(v.encode()), verified=0)
        for k, v in sources.items()
    }
    vocab = {s: i for i, s in enumerate(stems)}
    for g in test:
        lines = lines_for(g, stems)
        fixed_opts = opportunities(lines, fixed)
        groups = pairs(lines)
        paired_opts = [o for r in rules for o in options_for(r, groups, lines)]
        index = index_program("\n".join(lines))
        subdue = [
            (sum(chars(lines[i]) for i in slots) - chars(c), t[0], c, slots)
            for t in templates
            for slots, c in candidates(index, t)
        ]
        for k, options in (
            ("fixed", fixed_opts),
            ("paired", paired_opts),
            ("combined", fixed_opts + paired_opts),
            ("subdue", subdue),
        ):
            calls, occupied = pack(options)
            encoded = [c for _, c, _ in calls] + [
                l for i, l in enumerate(lines) if i not in occupied
            ]
            verify(g, expand(encoded, defs[k]), vocab)
            s = result[k]
            s["verified"] += 1
            s["covered"] += bool(calls)
            s["calls"] += len(calls)
            s["net_bytes"] += sum(map(chars, lines)) - sum(map(chars, encoded))
    save("large_frozen", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "small_induced",
            "large_induced",
            "large_frozen",
            "small_layers",
            "large_layers",
            "large_stitch",
        ],
    )
    mode = parser.parse_args().mode
    os.makedirs(OUT, exist_ok=True)
    size = mode.split("_")[0]
    stems = list(json.loads(read(os.path.join(DATA, "part_names.json"))))
    splits = datasets(size)
    if mode.endswith("_induced"):
        run_induced(size, splits, stems)
    elif mode == "large_frozen":
        large_frozen(splits, stems)
    elif mode == "large_stitch":
        from score_literal_stitch import score
        from stitch_ordered import ordered

        graphs = splits[1]
        texts = ["".join(l + "\n" for l in lines_for(g, stems)) for g in graphs]
        save(
            mode, score(graphs, [ordered(t.splitlines()) for t in texts], texts, stems)
        )
    else:
        run_layers(size, splits, stems)


def run_layers(size, splits, stems):
    prefix_dir = LARGE if size == "large" else os.path.join(OUT, "small_prefix")
    lower = read(os.path.join(prefix_dir, "graph_prefix.lego"))
    templates = {f.name: Template.parse(f) for f in ast.parse(lower).body}
    vocab = {s: i for i, s in enumerate(stems)}
    interfaces = {
        n: (len(t.stems) + len(t.parameters), list(range(len(t.stems))))
        for n, t in templates.items()
    }
    levels, admitted, upper = [], set(), ""
    result = {}
    for split, graphs in zip(("train", "heldout"), splits):
        models = {}
        for row, g in enumerate(graphs):
            lines, units, contacts = index_components(g, stems, templates.values())
            models[row] = hierarchy.Model(g, lines, units, contacts)
        frontier = set(templates)
        depth = 2
        while frontier and (split == "train" or depth <= len(levels) + 1):
            hits = hierarchy.scan(models, frontier)
            if split == "train":
                if depth == 2:
                    selected = learn(hits, templates, interfaces=interfaces)
                    admitted.update(
                        hierarchy.footprint(v)
                        for v in hierarchy.evidence(hits, selected).values()
                    )
                else:
                    selected, _ = hierarchy.construct_representatives(
                        hits, admitted, models, templates, interfaces, depth
                    )
                if not selected:
                    break
                levels.append(selected)
                for topo, (name, _, params, _) in selected.items():
                    interfaces[name] = hierarchy.interface(topo[0], params, interfaces)
                upper += "".join(r[3] for r in sorted(selected.values()))
            else:
                selected = levels[depth - 2]
            for witnesses in hierarchy.evidence(hits, selected).values():
                for row, unit in witnesses:
                    models[row].units.append(unit)
            frontier = {r[0] for r in selected.values()}
            depth += 1
        if size == "large":
            assert upper == read("results/iterative_components/library.lego")
        result[split] = {}
        for method, library in (("prefix", lower), ("hierarchy", lower + upper)):
            result[split][method] = score_units(models, library, vocab)
    save(size + "_layers", result)


def score_units(models, library, vocab):
    # Include literal handles, slot order, residual statements, and the complete frozen library.
    emitted = []

    def part(n, s, color):
        emitted.append(f"part({n!r}, {s!r}, color={color!r})")

    def connect(a, p, b, q, k, **kw):
        fields = [repr(v) for v in (a, p, b, q, k)] + [
            f"{n}={v!r}" for n, v in kw.items()
        ]
        emitted.append("connect(" + ", ".join(fields) + ")")

    env = dict(part=part, connect=connect)
    exec(library, env)
    counts = Counter()
    net = -len(library.encode())
    covered = baseline = 0
    for model in models.values():
        lines = model.lines
        baseline += sum(map(chars, lines))
        options = []
        for u in model.units:
            if u.name not in env:
                continue
            call = f"{u.name}(" + ", ".join(map(repr, u.args)) + f", slots={u.slots!r})"
            options.append(
                (
                    sum(chars(lines[i]) for i in u.slots) - chars(call),
                    u.name,
                    call,
                    u.slots,
                )
            )
        calls, occupied = pack(options)
        residual = [line for i, line in enumerate(lines) if i not in occupied]
        net += (
            sum(map(chars, lines))
            - sum(chars(c) for _, c, _ in calls)
            - sum(map(chars, residual))
        )
        restored = {}
        for name, call, _ in calls:
            expr = ast.parse(call, mode="eval").body
            emitted.clear()
            env[name](*(ast.literal_eval(a) for a in expr.args))
            restored.update(
                zip(ast.literal_eval(expr.keywords[0].value), emitted, strict=True)
            )
            counts[name] += 1
        residual_iter = iter(residual)
        verify(
            model.graph,
            "\n".join(
                restored[i] if i in restored else next(residual_iter)
                for i in range(len(lines))
            ),
            vocab,
        )
        covered += bool(calls)
    return dict(
        baseline=baseline,
        functions=len(ast.parse(library).body),
        library_bytes=len(library.encode()),
        covered=covered,
        calls=sum(counts.values()),
        net_bytes=net,
        verified=len(models),
        calls_by_function=counts,
    )


if __name__ == "__main__":
    main()
