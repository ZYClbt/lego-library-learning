"""Enumerate connected induced graphs, align roles and fit shared variables."""
import itertools
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

MIN_BRICKS = 2
MAX_BRICKS = 4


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


def extract(graph, row, stems, *, requested=None):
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
            and not np.signbit(graph["edge_rot"][i]).any()
        )
        links[min(a, b), max(a, b)].append(
            (a, b, pa, pb, repr(float(graph["edge_yaw"][i])), n + i, usable)
        )
    frontier = {(i,) for i in range(n)}
    for size in range(MIN_BRICKS, MAX_BRICKS + 1):
        children = {
            tuple(sorted((*nodes, m)))
            for nodes in frontier
            for m in set.union(*(adjacent[i] for i in nodes)).difference(nodes)
        }
        if requested is not None:
            children = requested.get(size, ())
        frontier = set()
        for nodes in sorted(children):
            edges = [
                e
                for pair in itertools.combinations(nodes, 2)
                for e in links.get(pair, ())
            ]
            if not all(e[-1] for e in edges):
                continue
            endpoints = tuple(
                sorted((nodes.index(a), nodes.index(b)) for a, b, *_ in edges)
            )
            shape, orders = alignments(size, endpoints)
            frontier.add(nodes)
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
                row, ids, slots, values
            )


@dataclass
class Rule:
    name: str
    topology: tuple
    exprs: tuple
    cols: tuple
    body: str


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
    for graph, row in zip(graphs, rows, strict=True):
        for topo, fixed, ties, o in extract(graph, row, stems):
            groups[topo].append((fixed, ties, o))
    return groups


def fit_families(items):
    """Pool occurrences by topology, type equality pattern and exact type tuple.

    Exact type assignments constrain only brick types. Other fields, such as
    color and port indices, remain arguments whenever they vary across examples.
    Fit before checking support so different brick combinations can jointly
    support an abstraction. Merge identical definitions before counting designs.
    """
    general, exact = defaultdict(list), defaultdict(list)
    for topology, ties, occurrence in items:
        general[topology, ()].append(occurrence)
        general[topology, ties].append(occurrence)
        exact[topology, occurrence.values[:topology[0]]].append(occurrence)

    candidates = {}
    for families in (general, exact):
        for (topology, _), examples in sorted(families.items()):
            if len(examples) < 2:
                continue
            rule = fit("component", topology, examples)
            key = topology, rule.exprs
            sources = {(o.row, tuple(sorted(o.nodes))) for o in examples}
            candidates.setdefault(key, (rule, set()))[1].update(sources)
    return [
        (rule, sources) for rule, sources in candidates.values()
        if len({row for row, _ in sources}) >= 2
    ]


def fixed_types(rule: Rule) -> bool:
    """Return true when all brick types are literal in the fitted definition."""
    return all(isinstance(x, str) for x in rule.exprs[:rule.topology[0]])


def initial_proposals(groups):
    """Reconstruct the proposal ordering used by the training-only warm start."""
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
