"""Learn a second layer over exact executable instances of a frozen component library."""
import ast
import itertools
import json
import os

import numpy as np
from collections import Counter, defaultdict
from dataclasses import dataclass

from component_subset import arrays, get_graph, lines_for
from evaluate_library import Template, bind
from learn_components import arguments
from bricknet_dsl import DATA, interpret

OUT = "results/nested_components"


@dataclass
class Unit:
    name: str
    nodes: tuple
    args: tuple
    slots: tuple


def instances(t, parts, contacts):
    choices = [
        [
            n
            for n, (stem, color) in enumerate(parts)
            if stem == s and (isinstance(expr, ast.Name) or bind(expr, color, {}))
        ]
        for s, expr in zip(t.stems, t.colors)
    ]
    if not all(choices):
        return []
    neighbors = [set() for _ in choices]
    for a, _, b, _, _ in t.contacts:
        neighbors[a].add(b)
        neighbors[b].add(a)
    order = [min(range(len(choices)), key=lambda i: len(choices[i]))]
    while len(order) < len(choices):
        order.append(
            min(
                (
                    j
                    for j in range(len(choices))
                    if j not in order and neighbors[j].intersection(order)
                ),
                key=lambda i: len(choices[i]),
            )
        )
    results = {}

    def extend(mapping, bindings):
        if len(mapping) == len(order):
            nodes = tuple(mapping[i] for i in range(len(order)))
            slots = list(nodes)
            for a, pa, b, pb, y in t.contacts:
                candidates = [
                    e
                    for e in contacts.get((nodes[a], nodes[b]), [])
                    if e[0:2] == (pa, pb)
                    and e[2] == "stud"
                    and not (e[3].keys() - {"yaw"})
                    and bind(y, e[3].get("yaw", 0.0), bindings.copy())
                    and e[4] not in slots
                ]
                if not candidates:
                    return
                slots.append(candidates[0][4])
            # Every internal contact, including parallel contacts, must be accounted for.
            if sum(
                len(contacts.get((a, b), ()))
                for a, b in itertools.permutations(nodes, 2)
            ) != len(t.contacts):
                return
            key = tuple(sorted(nodes))
            results.setdefault(
                key,
                Unit(
                    t.name,
                    nodes,
                    tuple("p" + str(n) for n in nodes)
                    + tuple(bindings[p] for p in t.parameters),
                    tuple(slots),
                ),
            )
            return
        i = order[len(mapping)]
        for n in choices[i]:
            if n in mapping.values():
                continue
            bindings2 = bindings.copy()
            if not bind(t.colors[i], parts[n][1], bindings2):
                continue
            mapping[i] = n
            for a, pa, b, pb, y in t.contacts:
                if i not in (a, b) or a not in mapping or b not in mapping:
                    continue
                found = False
                for qa, qb, kind, kw, _ in contacts.get((mapping[a], mapping[b]), ()):
                    if (
                        (qa, qb, kind) == (pa, pb, "stud")
                        and not kw.keys() - {"yaw"}
                        and bind(y, kw.get("yaw", 0.0), bindings2.copy())
                    ):
                        bind(y, kw.get("yaw", 0.0), bindings2)
                        found = True
                        break
                if not found:
                    break
            else:
                extend(mapping, bindings2)
            del mapping[i]

    extend({}, {})
    return list(results.values())


def index_components(graph, stems, templates):
    lines = lines_for(graph, stems)
    parts = []
    contacts = defaultdict(list)
    for i, line in enumerate(lines):
        op, args, kw = arguments(line)
        if op == "part":
            parts.append((args[1], kw["color"]))
        else:
            a, pa, b, pb, kind = args
            contacts[int(a[1:]), int(b[1:])].append((pa, pb, kind, kw, i))
    units = [u for t in templates for u in instances(t, parts, contacts)]
    return lines, units, contacts


def combinations_of_units(units, contacts, row):
    by_node = defaultdict(list)
    for i, u in enumerate(units):
        for j, n in enumerate(u.nodes):
            by_node[n].append((i, j))
    links = defaultdict(list)
    near = defaultdict(set)
    for (a, b), values in contacts.items():
        for i, ai in by_node[a]:
            for j, bj in by_node[b]:
                if i == j or not set(units[i].nodes).isdisjoint(units[j].nodes):
                    continue
                near[i].add(j)
                near[j].add(i)
                links[min(i, j), max(i, j)].extend(
                    (i, ai, j, bj, pa, pb, k, kw, s) for pa, pb, k, kw, s in values
                )
    candidates = {tuple(sorted((i, j))) for i in near for j in near[i]}
    candidates.update(
        tuple(sorted((i, j, k)))
        for i in near
        for j, k in itertools.combinations(near[i], 2)
        if set(units[j].nodes).isdisjoint(units[k].nodes)
    )
    hits = []
    for ids in sorted(candidates):
        cross = [
            e for pair in itertools.combinations(ids, 2) for e in links.get(pair, ())
        ]
        if any(k != "stud" or kw.keys() - {"yaw"} for *_, k, kw, s in cross):
            continue

        def alignment(order):
            names = tuple(units[i].name for i in order)
            edges = sorted(
                (
                    order.index(i),
                    ai,
                    order.index(j),
                    bj,
                    pa,
                    pb,
                    repr(kw.get("yaw", 0.0)),
                    s,
                )
                for i, ai, j, bj, pa, pb, k, kw, s in cross
            )
            return (
                (names, tuple(e[:4] for e in edges)),
                tuple(v for e in edges for v in e[4:7]),
                order,
                tuple(e[-1] for e in edges),
            )

        topo, values, order, edge_slots = min(
            alignment(order) for order in itertools.permutations(ids)
        )
        hits.append((topo, values, row, tuple(units[i] for i in order), edge_slots))
    return hits


def scan(graph, row, stems, templates):
    lines, units, contacts = index_components(graph, stems, templates)
    return lines, units, combinations_of_units(units, contacts, row)


def recurring_groups(hits):
    groups = defaultdict(list)
    for hit in hits:
        groups[hit[0]].append(hit)
    return [
        (topo, items)
        for topo, items in sorted(groups.items())
        if len({h[2] for h in items}) >= 2
    ]


def field_bindings(items):
    params, exprs, seen = [], [], {}
    for i, col in enumerate(zip(*(h[1] for h in items))):
        if len(set(col)) == 1:
            exprs.append(("literal", col[0]))
        else:
            parameter = seen.setdefault(("yaw" if i % 3 == 2 else "port", col), i)
            exprs.append(("param", parameter))
            if parameter == i:
                params.append(i)
    return exprs, params


def definition_lines(topo, name, exprs, params, templates, interfaces):
    names, edges = topo
    child_args = [
        [
            f"u{i}_{p}"
            for p in range(
                interfaces[c][0]
                if interfaces is not None
                else len(templates[c].stems) + len(templates[c].parameters)
            )
        ]
        for i, c in enumerate(names)
    ]
    args = sum(child_args, []) + [f"v{i}" for i in params]
    yield f"def {name}({', '.join(args)}):\n"
    for c, a in zip(names, child_args):
        yield f"    {c}({', '.join(a)})\n"
    fields = [str(v) if tag == "literal" else f"v{v}" for tag, v in exprs]
    for j, (a, ai, b, bi) in enumerate(edges):
        p, q, y = fields[j * 3 : j * 3 + 3]
        if interfaces is not None:
            ai = interfaces[names[a]][1][ai]
            bi = interfaces[names[b]][1][bi]
        yield f"    connect({child_args[a][ai]}, {p}, {child_args[b][bi]}, {q}, 'stud', yaw={y})\n"


def learn(hits, templates, *, interfaces=None, prefix="h"):
    rules = {}
    for i, (topo, items) in enumerate(recurring_groups(hits)):
        name = prefix + str(i).zfill(3)
        exprs, params = field_bindings(items)
        body = "".join(
            definition_lines(topo, name, exprs, params, templates, interfaces)
        )
        rules[topo] = (name, exprs, params, body)
    return rules


def main():
    os.makedirs(OUT, exist_ok=True)

    def read(path):
        with open(path) as f:
            return json.load(f)

    stems = list(read(os.path.join(DATA, "part_names.json")))
    vocab = {s: i for i, s in enumerate(stems)}
    splits = {
        "train": read("results/cohort_gallery/cohorts.json")["large"]["rows"],
        "heldout": read("results/induced_graph_rules/summary.json")["heldout_rows"],
    }
    with open("results/large_methods/graph_prefix.lego") as f:
        lower = f.read()
    ts = {f.name: Template.parse(f) for f in ast.parse(lower).body}
    full = arrays("sft")
    sizes = np.diff(full["node_ptr"])
    edges = np.diff(full["edge_ptr"])
    studs = np.diff(np.r_[0, np.cumsum(full["edge_kind"] <= 1)][full["edge_ptr"]])
    eligible = np.flatnonzero(
        (sizes >= 60) & (sizes <= 120) & (edges > 0) & (5 * studs >= 4 * edges)
    ).tolist()
    splits["additional_sft"] = sorted(
        set(eligible) - set(splits["train"]) - set(splits["heldout"])
    )
    report = {}
    for split, rows in splits.items():
        corpus = {}
        if split == "additional_sft":
            required = {
                names: Counter(vocab[s] for name in names for s in ts[name].stems)
                for names, _ in rules
            }
        for row in rows:
            graph = get_graph(full, row)
            candidates = ts
            if split == "additional_sft":
                inventory = Counter(graph["part_ids"].tolist())
                candidate_names = {
                    name
                    for names, count in required.items()
                    if count <= inventory
                    for name in names
                }
                if not candidate_names:
                    continue
                candidates = {name: ts[name] for name in sorted(candidate_names)}
            corpus[row] = scan(graph, row, stems, candidates.values())
        hits = [h for _, _, obs in corpus.values() for h in obs]
        if split == "train":
            rules = learn(hits, ts)
            library = "".join(r[3] for r in rules.values())
            with open(os.path.join(OUT, "library.lego"), "w") as f:
                f.write(library)
        emitted = []

        def part(handle, stem, color):
            emitted.append(f"part({handle!r}, {stem!r}, color={color!r})")

        def connect(a, p, b, q, k, **kw):
            args = ", ".join(
                [repr(v) for v in (a, p, b, q, k)]
                + [f"{x}={v!r}" for x, v in kw.items()]
            )
            emitted.append("connect(" + args + ")")

        env = {"part": part, "connect": connect}
        exec(lower + "\n" + library, env)
        examples = defaultdict(dict)
        counts = Counter()
        for topo, values, row, units, edges in hits:
            if topo not in rules:
                continue
            name, exprs, params, _ = rules[topo]
            if not all(
                value == (v if tag == "literal" else values[v])
                for value, (tag, v) in zip(values, exprs)
            ):
                continue
            args = sum((u.args for u in units), ()) + tuple(
                ast.literal_eval(values[i]) if i % 3 == 2 else values[i] for i in params
            )
            emitted.clear()
            env[name](*args)
            slots = sum((u.slots for u in units), ()) + edges
            assert len(set(slots)) == len(slots) == len(emitted)
            lines = corpus[row][0].copy()
            for slot, line in zip(slots, emitted):
                lines[slot] = line
            rebuilt = interpret("\n".join(lines), vocab)
            original = get_graph(full, row)
            assert all(
                (v.dtype, v.shape, v.tobytes())
                == (rebuilt[k].dtype, rebuilt[k].shape, rebuilt[k].tobytes())
                for k, v in original.items()
            )
            counts[name] += 1
            examples[name].setdefault(
                row,
                dict(
                    children=[u.name for u in units],
                    nodes=[u.nodes for u in units],
                    cross=[corpus[row][0][i] for i in edges],
                ),
            )
        report[split] = dict(
            rows_in_split=len(rows),
            models_with_searched_units=sum(bool(u) for _, u, _ in corpus.values()),
            unit_instances=sum(len(u) for _, u, _ in corpus.values()),
            models_with_calls=len({row for rs in examples.values() for row in rs}),
            verified_calls=sum(counts.values()),
            counts=counts,
            examples=examples,
        )
        print(
            split,
            len(rules),
            len(examples),
            report[split]["verified_calls"],
            flush=True,
        )
    with open(os.path.join(OUT, "witnesses.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
