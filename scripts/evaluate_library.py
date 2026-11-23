"""Evaluate the unchanged pilot DSL library on every eligible BrickNet val row."""
import ast
import csv
import hashlib
import io
import itertools
import json
import lzma
import os
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from bricknet_dsl import DATA, SCHEMA, encode, interpret
from learn_components import OUTPUT, arguments, chars, expand

RESULTS = os.path.join(DATA, "val_programs")


@dataclass
class Template:
    name: str
    stems: list
    parameters: list
    colors: list
    contacts: list

    @classmethod
    def parse(cls, definition: ast.FunctionDef) -> "Template":
        stems, handles, colors, contacts = [], [], [], []
        for stmt in definition.body:
            call = stmt.value
            args = call.args
            keywords = {k.arg: k.value for k in call.keywords}
            if call.func.id == "part":
                handles.append(args[0].id)
                stems.append(ast.literal_eval(args[1]))
                colors.append(keywords["color"])
            else:
                assert call.func.id == "connect" and ast.literal_eval(args[4]) == "stud"
                contacts.append((handles.index(args[0].id), ast.literal_eval(args[1]),
                                 handles.index(args[2].id), ast.literal_eval(args[3]),
                                 keywords.get("yaw", ast.Constant(0.0))))
        names = [param.arg for param in definition.args.args]
        assert names[:len(handles)] == handles
        return cls(definition.name, stems, names[len(handles):], colors, contacts)


def bind(expr: ast.expr, value, bindings: dict) -> bool:
    # Compare literals losslessly, including signed zero and repeated argument values.
    expected = (bindings.setdefault(expr.id, value) if isinstance(expr, ast.Name)
                else ast.literal_eval(expr))
    return repr(expected) == repr(value)


def opportunities(lines: list[str], templates: list[Template]) -> list:
    by_stem, by_pair, parts = defaultdict(list), defaultdict(list), {}
    for slot, line in enumerate(lines):
        op, args, kw = arguments(line)
        if op == "part":
            handle, stem = args
            parts[handle] = (slot, kw["color"])
            by_stem[stem].append(handle)
        else:
            a, pa, b, pb, kind = args
            by_pair[frozenset((a, b))].append(((a, pa, b, pb, kind), kw, slot))
    options = []
    for template in templates:
        for nodes in itertools.product(*(by_stem[s] for s in template.stems)):
            if len(set(nodes)) != len(nodes):
                continue
            bindings = {}
            if not all(bind(expr, parts[n][1], bindings) for expr, n in zip(template.colors, nodes)):
                continue
            internal = [edge for pair in itertools.combinations(nodes, 2)
                        for edge in by_pair.get(frozenset(pair), ())]
            if len(internal) != len(template.contacts):
                continue
            lookup = {key: (kw, slot) for key, kw, slot in internal}
            slots = [parts[n][0] for n in nodes]
            for a, pa, b, pb, yaw in template.contacts:
                edge = lookup.get((nodes[a], pa, nodes[b], pb, "stud"))
                if edge is None:
                    break
                kw, slot = edge
                if kw.keys() - {"yaw"} or not bind(yaw, kw.get("yaw", 0.0), bindings):
                    break
                slots.append(slot)
            else:
                args = [*nodes, *(bindings[p] for p in template.parameters)]
                call = f"{template.name}({', '.join(map(repr, args))}, slots={tuple(slots)!r})"
                saving = sum(chars(lines[s]) for s in slots) - chars(call)
                options.append((saving, template.name, call, slots))
    return options


def main() -> None:
    with open(os.path.join(OUTPUT, "library.lego"), "rb") as source:
        library = source.read()
    with open(os.path.join(DATA, "part_names.json")) as source:
        stems = list(json.load(source))
    vocab = {s: i for i, s in enumerate(stems)}
    defs = {fn.name: fn for fn in ast.parse(library).body}
    templates = [Template.parse(fn) for fn in defs.values()]
    with lzma.open(os.path.join(DATA, "val.npz.xz")) as source:
        with np.load(io.BytesIO(source.read()), allow_pickle=False) as archive:
            arrays = dict(archive)
    # (G+1,) int64 offsets delimiting graph-local part and contact arrays.
    nodes, edges = arrays["node_ptr"], arrays["edge_ptr"]
    sizes, contacts = np.diff(nodes), np.diff(edges)
    # (E+1,) int64 prefix count of stud-family contacts, identical to the pilot rule.
    prefix = np.r_[0, np.cumsum(np.isin(arrays["edge_kind"], [0, 1]), dtype=np.int64)]
    rows = np.flatnonzero((sizes >= 8) & (sizes <= 30) & (contacts > 0)
                          & (5 * np.diff(prefix[edges]) >= 4 * contacts))
    os.makedirs(RESULTS, exist_ok=True)
    matched, calls, covered, saved = (Counter() for _ in range(4))
    records = []
    for row in rows:
        graph = {}
        for field in SCHEMA:
            ptr = edges if field.startswith("edge_") else nodes
            graph[field] = arrays[field][ptr[row]:ptr[row+1]]
        lines = [ast.unparse(stmt) for stmt in ast.parse(encode(graph, stems)).body]
        options = opportunities(lines, templates)
        taken, used, invoked = set(), [], set()
        for gain, name, call, slots in sorted(options, key=lambda o: (-o[0], o[1], o[2])):
            matched[name] += 1
            if gain <= 0 or taken.intersection(slots):
                continue
            used.append(call)
            invoked.add(name)
            taken.update(slots)
            calls[name] += 1
            saved[name] += gain
        covered.update(invoked)
        rewritten = used + [s for j, s in enumerate(lines) if j not in taken]
        path = os.path.join(RESULTS, f"val_{row}.lego")
        with open(path, "w") as out:
            out.writelines(s + "\n" for s in rewritten)
        with open(path) as source:
            rebuilt = interpret(expand(source.read().splitlines(), defs), vocab)
        for field, expected in graph.items():
            actual = rebuilt[field]
            assert (actual.shape, actual.dtype, actual.tobytes()) == (expected.shape, expected.dtype, expected.tobytes()), (row, field)
        records.append((int(row), len(used), sum(map(chars, lines)), os.path.getsize(path)))
    with open(os.path.join(RESULTS, "models.csv"), "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["val_row", "calls", "primitive_bytes", "rewritten_bytes"])
        writer.writerows(records)
    baseline = sum(r[2] for r in records)
    rewritten = sum(r[3] for r in records)
    assert baseline - rewritten == sum(saved.values())
    print("Library SHA256:", hashlib.sha256(library).hexdigest())
    print("Rows / eligible / with calls / baseline / rewritten / library:",
          len(sizes), len(rows), sum(r[1] > 0 for r in records), baseline, rewritten, len(library))
    print("Macro | part stems | exact matches | calls | models | bytes saved")
    for template in templates:
        n = template.name
        print(n, "+".join(template.stems), matched[n], calls[n], covered[n], saved[n])


if __name__ == "__main__":
    main()
