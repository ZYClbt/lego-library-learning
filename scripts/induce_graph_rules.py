"""Induce executable rules from aligned recurrent induced subgraphs; probe after selection."""
import ast
import itertools
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from bricknet_dsl import DATA, interpret
from component_subset import arrays, get_graph, lines_for
from learn_components import chars, expand

OUT = "results/induced_graph_rules"


@lru_cache(None)
def alignments(n, endpoints):
    """Cache the permutations that yield the least directed multigraph encoding."""
    best, orders = None, []
    for order in itertools.permutations(range(n)):
        shape = tuple(sorted((order.index(a), order.index(b)) for a, b in endpoints))
        if best is None or shape < best:
            best, orders = shape, [order]
        elif shape == best:
            orders.append(order)
    return best, orders


def partition(values):
    return tuple(values.index(v) for v in values)


@dataclass
class Occurrence:
    row: int
    nodes: tuple
    slots: tuple
    values: tuple
    gross: int


def extract(graph, row, lines, stems):
    n = len(graph["part_ids"])
    labels = [stems[i] for i in graph["part_ids"]]
    adjacent = [set() for _ in labels]
    links = defaultdict(list)
    for i, (a, pa, b, pb) in enumerate(graph["edge_idx"].tolist()):
        adjacent[a].add(b)
        adjacent[b].add(a)
        usable = (
            graph["edge_kind"][i] == 0
            and not graph["edge_flip"][i]
            and not graph["edge_rot"][i].any()
        )
        links[min(a, b), max(a, b)].append(
            (a, b, pa, pb, repr(float(graph["edge_yaw"][i])), n + i, usable)
        )
    frontier = {(i,) for i in range(n)}
    for size in (2, 3, 4):
        children = {
            tuple(sorted((*nodes, m)))
            for nodes in frontier
            for m in set.union(*(adjacent[i] for i in nodes)).difference(nodes)
        }
        frontier = set()
        for nodes in sorted(children):
            edges = [
                e
                for pair in itertools.combinations(nodes, 2)
                for e in links.get(pair, ())
            ]
            if not all(e[-1] for e in edges):
                continue
            frontier.add(nodes)
            endpoints = tuple(
                sorted((nodes.index(a), nodes.index(b)) for a, b, *_ in edges)
            )
            shape, orders = alignments(size, endpoints)
            # Break automorphisms by observable labels and ports, without designating a base.
            def aligned(order):
                ids = tuple(nodes[i] for i in order)
                types = tuple(labels[i] for i in ids)
                contacts = sorted(
                    (ids.index(a), ids.index(b), pa, pb, y, slot)
                    for a, b, pa, pb, y, slot, _ in edges
                )
                return (
                    (
                        partition(types),
                        types,
                        tuple((pa, pb, y) for a, b, pa, pb, y, slot in contacts),
                    ),
                    ids,
                    contacts,
                )

            (ties, types, geometry), ids, contacts = min(
                aligned(order) for order in orders
            )
            values = (
                tuple(map(repr, types))
                + tuple(str(graph["colors"][i]) for i in ids)
                + tuple(v for pa, pb, y in geometry for v in (str(pa), str(pb), y))
            )
            slots = ids + tuple(c[-1] for c in contacts)
            fixed = (
                types,
                tuple(
                    (a, b, round(np.degrees(float(y)) % 360, 1) % 360)
                    for a, b, y in geometry
                ),
            )
            yield (size, shape), fixed, ties, Occurrence(
                row, ids, slots, values, sum(chars(lines[i]) for i in slots)
            )


@dataclass
class Rule:
    name: str
    topology: tuple
    exprs: tuple
    cols: tuple
    body: str

    def offer(self, o):
        values = o.values
        if any(
            values[i] != (values[x] if isinstance(x, int) else x)
            for i, x in enumerate(self.exprs)
        ):
            return None
        args = [repr("p" + str(i)) for i in o.nodes] + [values[i] for i in self.cols]
        call = f"{self.name}({', '.join(args)}, slots={o.slots!r})"
        return o.gross - chars(call), call, o


def fit(name, topology, items):
    n, edges = topology
    categories = ["type"] * n + ["color"] * n + ["port", "port", "yaw"] * len(edges)
    columns = zip(*(o.values for o in items))
    exprs = []
    seen = {}
    for i, values in enumerate(columns):
        if len(set(values)) == 1:
            exprs.append(values[0])
        else:
            exprs.append(seen.setdefault((categories[i], values), i))
    cols = tuple(seen.values())
    args = [f"n{i}" for i in range(n)] + [f"v{i}" for i in cols]

    def field(i):
        return f"v{exprs[i]}" if isinstance(exprs[i], int) else exprs[i]

    lines = [f"def {name}({', '.join(args)}):"]
    for i in range(n):
        lines.append(f"    part(n{i}, {field(i)}, color={field(n+i)})")
    for j, (a, b) in enumerate(edges):
        i = 2 * n + 3 * j
        lines.append(
            f"    connect(n{a}, {field(i)}, n{b}, {field(i+1)}, 'stud', yaw={field(i+2)})"
        )
    return Rule(name, topology, tuple(exprs), cols, "\n".join(lines) + "\n")


def load_records(graphs, rows, stems):
    groups = defaultdict(list)
    programs = {}
    for graph, row in zip(graphs, rows, strict=True):
        programs[row] = lines_for(graph, stems)
        for topo, fixed, ties, o in extract(graph, row, programs[row], stems):
            groups[topo].append((fixed, ties, o))
    return groups, programs


def propose(groups):
    rules = []
    unique = set()
    for topo, entries in sorted(groups.items()):
        support = defaultdict(set)
        for fixed, _, o in entries:
            support[fixed].add(o.row)
        clusters = defaultdict(list)
        for fixed, ties, o in entries:
            if len(support[fixed]) >= 2:
                for group in ((), ties):
                    clusters[group].append(o)
        for _, items in sorted(clusters.items()):
            if len({o.values[: topo[0]] for o in items}) < 2:
                continue
            rule = fit(f"r{len(rules):03}", topo, items)
            if (topo, rule.exprs) not in unique:
                unique.add((topo, rule.exprs))
                rules.append(rule)
    return rules


def offers(rules, groups):
    result = {}
    for r in rules:
        opts = [
            opt
            for _, _, o in groups.get(r.topology, [])
            if (opt := r.offer(o)) and opt[0] > 0
        ]
        result[r.name] = sorted(opts, key=lambda t: (-t[0], t[2].row, t[2].slots))
    return result


def pack(options, occupied):
    local = defaultdict(set)
    selected = []
    for gain, call, o in options:
        if occupied[o.row].isdisjoint(o.nodes) and local[o.row].isdisjoint(o.nodes):
            selected.append((gain, call, o))
            local[o.row].update(o.nodes)
    return selected


def bind(calls, occupied):
    for _, _, o in calls:
        occupied[o.row].update(o.nodes)


def select(rules, options):
    chosen = []
    calls = []
    occupied = defaultdict(set)
    remaining = list(rules)
    while remaining:
        best_gain = 0
        for r in remaining:
            batch = pack(options[r.name], occupied)
            gain = sum(o[0] for o in batch) - len(r.body.encode())
            if (
                gain > best_gain
                and len({o.row for _, _, o in batch}) >= 2
                and len({o.values[: r.topology[0]] for _, _, o in batch}) >= 2
            ):
                best_gain, best, best_batch = gain, r, batch
        if not best_gain:
            break
        chosen.append(best)
        remaining.remove(best)
        calls += best_batch
        bind(best_batch, occupied)
    return chosen, calls


def global_pack(rules, options):
    return pack(
        sorted(
            (v for r in rules for v in options[r.name]),
            key=lambda t: (-t[0], t[1], t[2].row),
        ),
        defaultdict(set),
    )


def prune_after_packing(rules, options):
    """Let overlapping calls from all topologies compete before charging definitions."""
    active = list(rules)
    while True:
        batch = global_pack(active, options)
        by_rule = defaultdict(list)
        for call in batch:
            by_rule[call[1].split("(")[0]].append(call)
        keep = []
        for r in active:
            hits = by_rule[r.name]
            if (
                sum(g for g, _, _ in hits) > len(r.body.encode())
                and len({o.row for _, _, o in hits}) >= 2
                and len({o.values[: r.topology[0]] for _, _, o in hits}) >= 2
            ):
                keep.append(r)
        if len(keep) == len(active):
            return active, batch
        active = keep


def paired_probe(rule):
    n, edges = rule.topology
    if n != 3:
        return None
    for base in range(n):
        a, b = [i for i in range(n) if i != base]
        dirs = lambda x: sorted(
            1 if p == base else -1 for p, q in edges if {p, q} == {base, x}
        )
        if (
            dirs(a)
            and dirs(a) == dirs(b)
            and all(base in edge for edge in edges)
            and isinstance(rule.exprs[a], int)
            and rule.exprs[a] == rule.exprs[b]
            and isinstance(rule.exprs[base], int)
            and rule.exprs[base] != rule.exprs[a]
        ):
            return base, a, b
    return None


def audit(graphs, rows, programs, rules, calls, stems):
    defs = {r.name: ast.parse(r.body).body[0] for r in rules}
    by_row = defaultdict(list)
    cost = sum(len(r.body.encode()) for r in rules)
    for gain, call, o in calls:
        by_row[o.row].append((call, o))
        cost -= gain
    vocab = {s: i for i, s in enumerate(stems)}
    for row, graph in zip(rows, graphs, strict=True):
        used = set()
        rewritten = []
        for call, o in by_row[row]:
            assert used.isdisjoint(o.slots)
            used.update(o.slots)
            rewritten.append(call)
        rebuilt = interpret(
            expand(
                rewritten + [l for i, l in enumerate(programs[row]) if i not in used],
                defs,
            ),
            vocab,
        )
        assert all(
            (v.dtype, v.shape, v.tobytes())
            == (rebuilt[k].dtype, rebuilt[k].shape, rebuilt[k].tobytes())
            for k, v in graph.items()
        )
    return dict(
        calls=len(calls),
        covered=sum(bool(v) for v in by_row.values()),
        verified=len(rows),
        net_bytes=-cost,
    )


def main():
    with open(os.path.join(DATA, "part_names.json")) as f:
        stems = list(json.load(f))
    with open("results/cohort_gallery/cohorts.json") as f:
        rows = json.load(f)["large"]["rows"]
    full = arrays("sft")
    graphs = [get_graph(full, r) for r in rows]
    groups, programs = load_records(graphs, rows, stems)
    proposals = propose(groups)
    train_options = offers(proposals, groups)
    forward, forward_calls = select(proposals, train_options)
    rules, calls = prune_after_packing(proposals, train_options)
    forward_audit = audit(graphs, rows, programs, forward, forward_calls, stems)
    report = dict(
        forward=dict(
            functions=len(forward),
            paired=sum(paired_probe(r) is not None for r in forward),
            **forward_audit,
        ),
        proposals=len(proposals),
        selected=len(rules),
        proposed_probe=sum(paired_probe(r) is not None for r in proposals),
        train=audit(graphs, rows, programs, rules, calls, stems),
    )
    sizes = np.diff(full["node_ptr"])
    edges = np.diff(full["edge_ptr"])
    studs = np.diff(np.r_[0, np.cumsum(full["edge_kind"] <= 1)][full["edge_ptr"]])
    pool = sorted(
        set(
            np.flatnonzero(
                (sizes >= 60) & (sizes <= 120) & (edges > 0) & (5 * studs >= 4 * edges)
            ).tolist()
        )
        - set(rows)
    )
    inventories = {tuple(sorted(g["part_ids"].tolist())) for g in graphs}
    held = []
    for r in np.random.default_rng(966).permutation(pool).tolist():
        inv = tuple(sorted(get_graph(full, r)["part_ids"].tolist()))
        if inv not in inventories:
            inventories.add(inv)
            held.append(r)
            if len(held) == 80:
                break
    test = [get_graph(full, r) for r in held]
    test_groups, test_programs = load_records(test, held, stems)
    forward_test = global_pack(forward, offers(forward, test_groups))
    report["forward_heldout"] = audit(
        test, held, test_programs, forward, forward_test, stems
    )
    opts = offers(rules, test_groups)
    frozen = global_pack(rules, opts)
    report["heldout"] = audit(test, held, test_programs, rules, frozen, stems)
    report["heldout_rows"] = held
    report["paired"] = {}
    probe_rules = [r for r in proposals if paired_probe(r) is not None]
    probe_calls = global_pack(probe_rules, offers(probe_rules, test_groups))
    known_adj = {
        frozenset((repr(stems[g["part_ids"][a]]), repr(stems[g["part_ids"][b]])))
        for g in graphs
        for a, _, b, _ in g["edge_idx"]
    }
    familiar = {repr(stems[i]) for g in graphs for i in g["part_ids"]}
    report["probe_only_heldout"] = audit(
        test, held, test_programs, probe_rules, probe_calls, stems
    )
    all_seen = set()
    for r in probe_rules:
        probe = paired_probe(r)
        b, l, _ = probe
        assignment = lambda o: (o.values[b], o.values[l])
        train_pos = {assignment(o) for _, _, o in groups[r.topology] if r.offer(o)}
        train = [o for _, call, o in calls if call.startswith(r.name + "(")]
        used = [o for _, call, o in frozen if call.startswith(r.name + "(")]
        paired_only = [o for _, call, o in probe_calls if call.startswith(r.name + "(")]
        novel = {
            assignment(o)
            for o in used
            if set(assignment(o)) <= familiar
            and frozenset(assignment(o)) not in known_adj
        }
        all_seen.update(novel)
        pos = [(o, fixed) for fixed, _, o in groups[r.topology] if r.offer(o)]
        source_models = defaultdict(set)
        for o, fixed in pos:
            source_models[fixed].add(o.row)
        # Compare the child-side connector indices and directions post hoc.
        # Separate constants and variable names in the equality test.
        def template_interface(leaf):
            def term(x):
                return (isinstance(x, int), str(x))

            return sorted(
                (
                    u == b,
                    term(r.exprs[6 + 3 * j + int(v == leaf)]),
                    term(r.exprs[8 + 3 * j]),
                )
                for j, (u, v) in enumerate(r.topology[1])
                if leaf in (u, v)
            )

        report["paired"][r.name] = dict(
            selected=r in rules,
            recurrent_fixed_components_matching=sum(
                len(v) >= 2 for v in source_models.values()
            ),
            exact_child_interfaces=template_interface(l)
            == template_interface(probe[2]),
            train_matching_models=len({o.row for o, _ in pos}),
            train_matching_type_pairs=len({assignment(o) for o, _ in pos}),
            heldout_probe_only_calls=len(paired_only),
            novel_familiar_pairs=len(novel),
            novel_examples=[
                dict(
                    row=o.row,
                    nodes=o.nodes,
                    base=ast.literal_eval(assignment(o)[0]),
                    child=ast.literal_eval(assignment(o)[1]),
                )
                for o in used
                if assignment(o) in novel
            ][:2],
            base=b,
            children=probe[1:],
            train_calls=len(train),
            train_models=len({o.row for o in train}),
            train_type_pairs=len({assignment(o) for o in train}),
            heldout_calls=len(used),
            heldout_models=len({o.row for o in used}),
            unseen_type_pairs=len({assignment(o) for o in used} - train_pos),
            examples=[
                dict(row=o.row, nodes=o.nodes, types=o.values[:3])
                for o in (train or [o for o, _ in pos])[:3]
            ],
        )
    report["novel_familiar_pairs_union"] = len(all_seen)
    report["paired_train_models"] = len(
        {o.row for _, call, o in calls if call.split("(")[0] in report["paired"]}
    )
    report["paired_test_models"] = len(
        {o.row for _, call, o in frozen if call.split("(")[0] in report["paired"]}
    )
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "probe_candidates.lego"), "w") as f:
        f.write("".join(r.body for r in probe_rules))
    with open(os.path.join(OUT, "library.lego"), "w") as f:
        f.write("".join(r.body for r in rules))
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(report, f, indent=2)
    print({k: v for k, v in report.items() if k != "heldout_rows"}, flush=True)


if __name__ == "__main__":
    main()
