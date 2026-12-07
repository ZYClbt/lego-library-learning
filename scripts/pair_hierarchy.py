"""Learn connected LEGO functions by bottom-up contraction; keep singleton bricks available."""
import argparse
import ast
import itertools
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass

from component_subset import lines_for
from learn_components import arguments, chars
from method_matrix import datasets, read, score_units
from nested_components import Unit, index_components
from evaluate_library import Template
from iterative_components import Model

OUT = "results/pair_hierarchy"


def call(unit):
    return (
        f"{unit.name}(" + ", ".join(map(repr, unit.args)) + f", slots={unit.slots!r})"
    )


@dataclass
class Assembly:
    model: Model
    active: list
    edges: list


def prepare(graph, stems, templates):
    lines, units, contacts = index_components(graph, stems, templates)
    leaf = [
        Unit("brick_" + stems[s], (i,), (f"p{i}", int(graph["colors"][i])), (i,))
        for i, s in enumerate(graph["part_ids"])
    ]
    edges = [
        (a, b, p, q, k, tuple((key, repr(v)) for key, v in kw.items()), slot)
        for (a, b), records in contacts.items()
        for p, q, k, kw, slot in records
    ]
    # In the prefix control choose the most useful disjoint seeds, keeping all matches for scoring.
    occupied = set()
    active = []
    for gain, _, _, u in sorted(
        (
            (sum(chars(lines[i]) for i in u.slots) - chars(call(u)), u.name, u.nodes, u)
            for u in units
        ),
        key=lambda x: (-x[0], x[1], x[2]),
    ):
        if gain > 0 and occupied.isdisjoint(u.nodes):
            occupied.update(u.nodes)
            active.append(u)
    active.extend(u for u in leaf if occupied.isdisjoint(u.nodes))
    return Assembly(Model(graph, lines, units, contacts), active, edges)


def candidates(assembly, frontier, first):
    active = assembly.active
    owners = {
        node: (i, j) for i, u in enumerate(active) for j, node in enumerate(u.nodes)
    }
    near = defaultdict(set)
    contacts = defaultdict(list)
    for a, b, p, q, k, kw, s in assembly.edges:
        i, ai = owners[a]
        j, bj = owners[b]
        if i != j:
            near[i].add(j)
            near[j].add(i)
            contacts[tuple(sorted((i, j)))].append((i, ai, j, bj, p, q, k, kw, s))
    groups = set(contacts)
    if not first:
        groups.update(
            tuple(sorted((i, j, k)))
            for i in near
            for j, k in itertools.combinations(near[i], 2)
        )
    for group in sorted(groups):
        if not first and not any(active[i].name in frontier for i in group):
            continue
        cross = [
            e
            for pair in itertools.combinations(group, 2)
            for e in contacts.get(pair, ())
        ]

        def describe(order):
            names = tuple(active[i].name for i in order)
            edges = sorted(
                (order.index(i), ai, order.index(j), bj, p, q, k, kw, s)
                for i, ai, j, bj, p, q, k, kw, s in cross
            )
            return (
                (names, tuple(e[:-1] for e in edges)),
                tuple(e[-1] for e in edges),
                order,
            )

        signature, slots, order = min(
            describe(order) for order in itertools.permutations(group)
        )
        yield signature, tuple(active[i] for i in order), slots


def definition(name, key, interfaces):
    names, edges = key
    args = []
    body = []
    handles = []
    for i, child in enumerate(names):
        single = child.startswith("brick_")
        arity, positions = (2, [0]) if single else interfaces[child]
        fields = [f"u{i}_{j}" for j in range(arity)]
        handles.append([len(args) + j for j in positions])
        args.extend(fields)
        body.append(
            f"part({fields[0]}, {child[6:]!r}, color={fields[1]})"
            if single
            else f"{child}(" + ", ".join(fields) + ")"
        )
    for i, ai, j, bj, p, q, k, kw in edges:
        extra = "".join(f", {key}={v}" for key, v in kw)
        body.append(
            f"connect({args[handles[i][ai]]}, {p}, {args[handles[j][bj]]}, {q}, {k!r}{extra})"
        )
    source = (
        f"def {name}("
        + ", ".join(args)
        + "):\n"
        + "".join(f"    {line}\n" for line in body)
    )
    return source, (len(args), sum(handles, []))


def offer(name, hit, lines):
    children, slots = hit
    unit = Unit(
        name,
        tuple(n for c in children for n in c.nodes),
        tuple(a for c in children for a in c.args),
        tuple(s for c in children for s in c.slots) + slots,
    )
    before = sum(
        chars(lines[c.slots[0]]) if c.name.startswith("brick_") else chars(call(c))
        for c in children
    )
    return before + sum(chars(lines[s]) for s in slots) - chars(call(unit)), unit


def run(size, seed):
    stems = list(json.loads(read("data/bricknet/part_names.json")))
    vocab = {s: i for i, s in enumerate(stems)}
    prefix = (
        read(
            (
                "results/large_methods"
                if size == "large"
                else "results/method_matrix/small_prefix"
            )
            + "/graph_prefix.lego"
        )
        if seed == "prefix"
        else ""
    )
    templates = [Template.parse(f) for f in ast.parse(prefix).body]
    interfaces = {
        t.name: (len(t.stems) + len(t.parameters), list(range(len(t.stems))))
        for t in templates
    }
    frozen = []
    sources = [prefix]
    catalogue = {}
    result = {}
    for train, graphs in zip((True, False), datasets(size)):
        assemblies = [prepare(g, stems, templates) for g in graphs]
        frontier = {t.name for t in templates}
        depth = 1 if seed == "pair" else 2
        levels = []
        while True:
            first = depth == 1
            index = depth - (1 if seed == "pair" else 2)
            if not train and index >= len(frozen):
                break
            groups = defaultdict(list)
            for row, a in enumerate(assemblies):
                for key, children, slots in candidates(a, frontier, first):
                    groups[key].append((row, (children, slots)))
            if train:
                ranked = []
                recurring = 0
                for key, items in sorted(groups.items()):
                    if len({r for r, h in items}) < 2:
                        continue
                    name = f"P{depth}_{recurring:03}"
                    recurring += 1
                    source, interface = definition(name, key, interfaces)
                    offers = [
                        (row, *offer(name, h, assemblies[row].model.lines))
                        for row, h in items
                    ]
                    upper = sum(max(0, g) for _, g, _ in offers) - len(source.encode())
                    if upper > 0:
                        ranked.append((-upper, name, key, source, interface, offers))
                ranked.sort(key=lambda v: v[:2])
            else:
                ranked = [
                    (
                        0,
                        name,
                        key,
                        source,
                        interface,
                        [
                            (r, *offer(name, h, assemblies[r].model.lines))
                            for r, h in groups.get(key, [])
                        ],
                    )
                    for name, key, source, interface in frozen[index]
                ]
            occupied = defaultdict(set)
            additions = defaultdict(list)
            selected = []
            for _, name, key, source, interface, offers in ranked:
                used = defaultdict(set)
                keep = []
                for r, g, u in sorted(offers, key=lambda v: (-v[1], v[0], v[2].nodes)):
                    if (
                        g > 0
                        and occupied[r].isdisjoint(u.nodes)
                        and used[r].isdisjoint(u.nodes)
                    ):
                        used[r].update(u.nodes)
                        keep.append((r, g, u))
                if train and (
                    len(used) < 2 or sum(g for _, g, _ in keep) <= len(source.encode())
                ):
                    continue
                selected.append((name, key, source, interface))
                if train:
                    interfaces[name] = interface
                    catalogue[name] = dict(
                        children=key[0],
                        bricks=len(interface[1]),
                        support=len(used),
                        example_row=keep[0][0],
                        example_nodes=keep[0][2].nodes,
                    )
                for r, g, u in offers:
                    assemblies[r].model.units.append(u)
                for r, g, u in keep:
                    occupied[r].update(u.nodes)
                    additions[r].append(u)
            levels.append(
                dict(
                    depth=depth,
                    candidates=len(groups),
                    occurrences=sum(map(len, groups.values())),
                    functions=len(selected),
                    calls=sum(map(len, additions.values())),
                    models=len(additions),
                )
            )
            if train and not selected:
                break
            if train:
                frozen.append(selected)
                sources.append("".join(row[2] for row in selected))
            for r, units in additions.items():
                a = assemblies[r]
                a.active = [
                    u for u in a.active if occupied[r].isdisjoint(u.nodes)
                ] + units
            frontier = {row[0] for row in selected}
            depth += 1
        # Check each offered instance, including all candidates for the final rewrite.
        for assembly in assemblies:
            for unit in assembly.model.units:
                nodes = set(unit.nodes)
                internal = [
                    (a, b, slot)
                    for a, b, _, _, _, _, slot in assembly.edges
                    if a in nodes and b in nodes
                ]
                assert len(nodes) >= 2 and set(unit.slots) == nodes | {
                    slot for _, _, slot in internal
                }
                reached = {unit.nodes[0]}
                for _ in nodes:
                    for a, b, _ in internal:
                        if a in reached or b in reached:
                            reached.update((a, b))
                assert reached == nodes
        models = {i: a.model for i, a in enumerate(assemblies)}
        libraries = [prefix] + ["".join(sources[: i + 2]) for i in range(len(frozen))]
        scores = [score_units(models, lib, vocab) for lib in libraries]
        result["train" if train else "heldout"] = dict(levels=levels, scores=scores)
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, size + "_" + seed)
    with open(base + ".lego", "w") as f:
        f.write("".join(sources))
    with open(base + ".json", "w") as f:
        json.dump(dict(catalogue=catalogue, **result), f, indent=2)
    print(
        size,
        seed,
        [(r["depth"], r["functions"]) for r in result["train"]["levels"]],
        result["heldout"]["scores"][-1]["net_bytes"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("small", "large"))
    parser.add_argument("seed", choices=("pair", "prefix"))
    args = parser.parse_args()
    run(args.size, args.seed)
