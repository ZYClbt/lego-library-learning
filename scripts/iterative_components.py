"""Iterate the frozen-component learner to a training fixed point; replay on untouched graphs."""
import ast
import itertools
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from bricknet_dsl import DATA, interpret
from component_subset import arrays, get_graph
from evaluate_library import Template
from nested_components import (
    Unit,
    combinations_of_units,
    index_components,
    learn,
    recurring_groups,
    field_bindings,
    definition_lines,
)

OUT = "results/iterative_components"


def read(path):
    with open(path) as f:
        return json.load(f)


@dataclass
class Model:
    graph: dict
    lines: list
    units: list
    contacts: dict


def scan(models, frontier):
    hits = []
    for row, m in models.items():
        if any(u.name in frontier for u in m.units):
            hits.extend(
                h
                for h in combinations_of_units(m.units, m.contacts, row)
                if frontier.intersection(h[0][0])
            )
    return hits


def promote(rule, hit):
    name, exprs, params, _ = rule
    _, values, row, children, cross = hit
    if any(
        v != (other if kind == "literal" else values[other])
        for v, (kind, other) in zip(values, exprs)
    ):
        return None
    args = tuple(itertools.chain.from_iterable(c.args for c in children)) + tuple(
        float(values[i]) if i % 3 == 2 else values[i] for i in params
    )
    nodes = tuple(itertools.chain.from_iterable(c.nodes for c in children))
    slots = tuple(itertools.chain.from_iterable(c.slots for c in children)) + cross
    return Unit(name, nodes, args, slots)


def interface(children, params, interfaces):
    arity = 0
    handles = []
    for child in children:
        count, positions = interfaces[child]
        handles.extend(arity + i for i in positions)
        arity += count
    return arity + len(params), handles


def evidence(hits, rules):
    result = defaultdict(list)
    for h in hits:
        topo = h[0]
        if topo in rules and (unit := promote(rules[topo], h)) is not None:
            result[topo].append((h[2], unit))
    return result


def footprint(witnesses):
    return frozenset((row, tuple(sorted(u.nodes))) for row, u in witnesses)


def incremental_bytes(hits, rules, models):
    """Compare a nested call with direct child calls using the same outer slot schedule."""

    def call_bytes(unit):
        return len((unit.name + "(" + ", ".join(map(repr, unit.args)) + ")\n").encode())

    gains = defaultdict(list)
    for hit in hits:
        topo, _, row, children, edges = hit
        if topo not in rules or (parent := promote(rules[topo], hit)) is None:
            continue
        before = sum(call_bytes(c) for c in children) + sum(
            len((models[row].lines[s] + "\n").encode()) for s in edges
        )
        gains[parent.name].append((before - call_bytes(parent), row, parent.nodes))
    net = {}
    for name, _, _, body in rules.values():
        used = defaultdict(set)
        value = -len(body.encode())
        for gain, row, nodes in sorted(gains[name], reverse=True):
            if gain > 0 and used[row].isdisjoint(nodes):
                value += gain
                used[row].update(nodes)
        net[name] = value
    return net


def construct_representatives(hits, admitted, models, templates, interfaces, depth):
    # Every observed training hit satisfies bindings fitted from these same hits.
    # Aggregate full cross-model support before deciding equivalence.
    groups = recurring_groups(hits)
    best = {}
    for i, (topo, items) in enumerate(groups):
        fp = frozenset(
            (row, tuple(sorted(n for c in children for n in c.nodes)))
            for _, _, row, children, _ in items
        )
        if fp in admitted:
            continue
        name = f"L{depth}_{i:03}"
        exprs, params = field_bindings(items)
        rule = (name, exprs, params, "")
        length = sum(
            len(line.encode())
            for line in definition_lines(topo, *rule[:3], templates, interfaces)
        )
        gross = incremental_bytes(items, {topo: rule}, models)[name]
        rank = (length - gross, length, name)
        if fp not in best or rank < best[fp][0]:
            best[fp] = (rank, topo, rule)
    selected = {}
    for _, topo, rule in sorted(best.values()):
        body = "".join(definition_lines(topo, *rule[:3], templates, interfaces))
        selected[topo] = (*rule[:3], body)
    admitted.update(best)
    return selected, len(groups)


def apply(models, rules, witnesses, env, vocab):
    emitted = []

    def part(h, s, color):
        emitted.append(f"part({h!r}, {s!r}, color={color!r})")

    def connect(a, p, b, q, k, **kw):
        args = [repr(v) for v in (a, p, b, q, k)] + [
            f"{n}={v!r}" for n, v in kw.items()
        ]
        emitted.append("connect(" + ", ".join(args) + ")")

    env.update(part=part, connect=connect)
    exec("\n".join(r[3] for r in rules.values()), env)
    counts = Counter()
    rows = defaultdict(set)
    node_sets = set()
    examples = {}
    for topo, instances in witnesses.items():
        for row, u in instances:
            emitted.clear()
            env[u.name](*u.args)
            assert len(set(u.slots)) == len(u.slots) == len(emitted)
            m = models[row]
            lines = m.lines.copy()
            for i, line in zip(u.slots, emitted):
                lines[i] = line
            rebuilt = interpret("\n".join(lines), vocab)
            assert all(
                (v.dtype, v.shape, v.tobytes())
                == (rebuilt[k].dtype, rebuilt[k].shape, rebuilt[k].tobytes())
                for k, v in m.graph.items()
            )
            counts[u.name] += 1
            rows[u.name].add(row)
            node_sets.add((row, tuple(sorted(u.nodes))))
            examples.setdefault(u.name, dict(row=row, nodes=u.nodes, children=topo[0]))
            m.units.append(u)
    return dict(
        functions=len(counts),
        models=len(set().union(*rows.values())),
        calls=sum(counts.values()),
        distinct_placements=len(node_sets),
        model_rows={k: sorted(v) for k, v in rows.items()},
        examples=examples,
    )


def main():
    os.makedirs(OUT, exist_ok=True)
    stems = list(read(os.path.join(DATA, "part_names.json")))
    vocab = {s: i for i, s in enumerate(stems)}
    with open("results/large_methods/graph_prefix.lego") as f:
        lower = f.read()
    ts = {f.name: Template.parse(f) for f in ast.parse(lower).body}
    interfaces = {
        n: (len(t.stems) + len(t.parameters), list(range(len(t.stems))))
        for n, t in ts.items()
    }
    previous = read("results/nested_components/witnesses.json")
    full = arrays("sft")
    splits = {
        "train": read("results/cohort_gallery/cohorts.json")["large"]["rows"],
        "heldout": read("results/induced_graph_rules/summary.json")["heldout_rows"],
    }
    sizes = np.diff(full["node_ptr"])
    edges = np.diff(full["edge_ptr"])
    studs = np.diff(np.r_[0, np.cumsum(full["edge_kind"] <= 1)][full["edge_ptr"]])
    valid = set(
        np.flatnonzero(
            (sizes >= 60) & (sizes <= 120) & (edges > 0) & (5 * studs >= 4 * edges)
        ).tolist()
    )
    splits["additional_sft"] = sorted(
        valid - set(splits["train"]) - set(splits["heldout"])
    )
    levels = []
    report = {}
    admitted = set()
    for split, rows in splits.items():
        models = {}
        # Every level >=3 contains a level-2 call. Its prior exhaustive frozen scan
        # is an exact row filter, including for mixed-depth compositions.
        eligible_rows = (
            rows
            if split != "additional_sft"
            else sorted(
                {int(i) for rs in previous[split]["examples"].values() for i in rs}
            )
        )
        for row in eligible_rows:
            graph = get_graph(full, row)
            lines, units, contacts = index_components(graph, stems, ts.values())
            models[row] = Model(graph, lines, units, contacts)
        env = {}
        exec(lower, env)
        frontier = set(ts)
        depth = 2
        result = {}
        report[split] = result
        while split == "train" or depth <= len(levels) + 1:
            hits = scan(models, frontier)
            if split == "train":
                if depth == 2:
                    selected = learn(hits, ts, interfaces=interfaces)
                    gains = incremental_bytes(hits, selected, models)
                    selected = dict(
                        sorted(
                            selected.items(),
                            key=lambda item: (
                                -gains[item[1][0]],
                                len(item[1][3]),
                                item[1][0],
                            ),
                        )
                    )
                    admitted.update(
                        footprint(v) for v in evidence(hits, selected).values()
                    )
                    recurring = len(selected)
                else:
                    selected, recurring = construct_representatives(
                        hits, admitted, models, ts, interfaces, depth
                    )
                if not selected:
                    result[str(depth)] = dict(
                        candidate_calls=len(hits), recurring=recurring, selected=0
                    )
                    break
                levels.append(selected)
                for topo, (name, _, params, _) in selected.items():
                    interfaces[name] = interface(topo[0], params, interfaces)
            else:
                selected = levels[depth - 2]
            score = apply(models, selected, evidence(hits, selected), env, vocab)
            if depth == 2:
                assert score["model_rows"] == {
                    n: sorted(map(int, rs))
                    for n, rs in previous[split]["examples"].items()
                }
                assert score["calls"] == previous[split]["verified_calls"]
            result[str(depth)] = dict(selected=len(selected), **score)
            if split == "train":
                result[str(depth)]["standalone_incremental_bytes"] = incremental_bytes(
                    hits, selected, models
                )
                result[str(depth)].update(
                    recurring=recurring, candidate_calls=len(hits)
                )
            print(
                split, depth, len(selected), score["models"], score["calls"], flush=True
            )
            depth += 1
            frontier = {r[0] for r in selected.values()}
    with open(os.path.join(OUT, "library.lego"), "w") as f:
        for level in levels:
            f.write("".join(r[3] for r in sorted(level.values())))
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
