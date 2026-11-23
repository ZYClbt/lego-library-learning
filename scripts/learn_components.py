"""Learn one level of executable stud-component macros from the pilot DSL."""
import ast
import itertools
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from bricknet_dsl import DATA, PILOT, PROGRAMS, SCHEMA, interpret

OUTPUT = os.path.join(PILOT, "library")


def read_program(path: str) -> list[str]:
    with open(path) as source:
        return [ast.unparse(stmt) for stmt in ast.parse(source.read()).body]


def arguments(line: str) -> tuple:
    call = ast.parse(line, mode="eval").body
    return (call.func.id, [ast.literal_eval(a) for a in call.args],
            {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords})


@dataclass
class Match:
    model: int
    nodes: tuple
    slots: tuple
    values: tuple


def mine(model: int, lines: list[str], groups: dict) -> None:
    parts, contacts, neighbors = {}, defaultdict(list), defaultdict(set)
    for slot, line in enumerate(lines):
        op, args, kw = arguments(line)
        if op == "part":
            node, stem = args
            parts[node] = (slot, stem, kw["color"])
        else:
            a, pa, b, pb, kind = args
            contacts[frozenset((a, b))].append((a, pa, b, pb, kind, kw, slot))
            neighbors[a].add(b)
            neighbors[b].add(a)

    candidates = list(contacts)
    for center, adjacent in neighbors.items():
        for a, b in itertools.combinations(sorted(adjacent), 2):
            if b not in neighbors[a]:
                candidates.append(frozenset((center, a, b)))
    for candidate in candidates:
        internal = [edge for pair in itertools.combinations(candidate, 2)
                    for edge in contacts.get(frozenset(pair), [])]
        if any(e[4] != "stud" or e[5].keys() - {"yaw"} for e in internal):
            continue
        # Canonicalize labels on at most three nodes, retaining all parallel contacts.
        def describe(order: tuple) -> tuple:
            rows = sorted((order.index(a), pa, order.index(b), pb,
                           round(math.degrees(kw.get("yaw", 0.0)) % 360, 1) % 360, slot)
                          for a, pa, b, pb, _, kw, slot in internal)
            signature = (tuple(parts[n][1] for n in order), tuple(r[:-1] for r in rows))
            return signature, tuple(r[-1] for r in rows)

        order = min(itertools.permutations(sorted(candidate)), key=lambda o: (describe(o)[0], o))
        signature, edge_slots = describe(order)
        raw_yaws = {e[-1]: e[5].get("yaw", 0.0) for e in internal}
        match = Match(model, order, tuple(parts[n][0] for n in order) + edge_slots,
                      tuple(parts[n][2] for n in order) + tuple(raw_yaws[s] for s in edge_slots))
        groups[signature].append(match)


@dataclass
class Macro:
    name: str
    definition: str
    calls: list


def generalize(name: str, signature: tuple, matches: list[Match]) -> Macro:
    stems, contacts = signature
    handles = [f"n{i}" for i in range(len(stems))]
    parameters, columns, expressions = [], [], []
    # Anti-unify each argument across the occurrences; identical varying columns share a parameter.
    # repr distinguishes +0.0 and -0.0, which compare equal as Python floats.
    for i, values in enumerate(zip(*(m.values for m in matches))):
        column = tuple(map(repr, values))
        if len(set(column)) == 1:
            expressions.append(column[0])
        else:
            if column not in columns:
                columns.append(column)
                parameters.append(("color" if i < len(stems) else "yaw") + str(i if i < len(stems) else i-len(stems)))
            expressions.append(parameters[columns.index(column)])
    body = [f"part({h}, {stem!r}, color={expr})" for h, stem, expr in zip(handles, stems, expressions)]
    for i, (a, pa, b, pb, _) in enumerate(contacts):
        expr = expressions[len(stems) + i]
        yaw = "" if expr == "0.0" else f", yaw={expr}"
        body.append(f"connect({handles[a]}, {pa}, {handles[b]}, {pb}, 'stud'{yaw})")
    definition = f"def {name}({', '.join(handles + parameters)}):\n" + "".join(f"    {line}\n" for line in body)
    calls = []
    for i, match in enumerate(matches):
        args = list(map(repr, match.nodes)) + [col[i] for col in columns]
        calls.append((match, f"{name}({', '.join(args)}, slots={match.slots!r})"))
    return Macro(name, definition, calls)


def chars(line: str) -> int:
    return len((line + "\n").encode())


def choose(macros: list[Macro], programs: dict) -> tuple:
    occupied = defaultdict(set)
    selected, uses = [], defaultdict(list)
    while True:
        best_gain, best_macro, best_calls = 0, None, []
        for macro in macros:
            if macro.name in selected:
                continue
            taken = defaultdict(set)
            calls = []
            gain = -len(macro.definition.encode())
            opportunities = [(sum(chars(programs[m.model][s]) for s in m.slots) - chars(call), m, call)
                             for m, call in macro.calls]
            for saving, m, call in sorted(opportunities, key=lambda item: -item[0]):
                if saving <= 0 or (taken[m.model] | occupied[m.model]).intersection(m.slots):
                    continue
                gain += saving
                taken[m.model].update(m.slots)
                calls.append((m, call))
            if gain > best_gain and len({m.model for m, _ in calls}) >= 2:
                best_gain, best_macro, best_calls = gain, macro, calls
        if best_macro is None:
            return selected, uses, occupied
        selected.append(best_macro.name)
        for match, call in best_calls:
            occupied[match.model].update(match.slots)
            uses[match.model].append(call)


def expand(lines: list[str], definitions: dict) -> str:
    # slots is call-site metadata counting primitive statements from zero.
    # It restores interleaved external contacts and the original ordering.
    assigned, remaining = {}, []
    for line in lines:
        name, args, kwargs = arguments(line)
        if name not in definitions:
            remaining.append(line)
            continue
        fn = definitions[name]
        bindings = dict(zip((p.arg for p in fn.args.args), args, strict=True))
        def instantiate(expr: ast.expr) -> str:
            return repr(bindings[expr.id]) if isinstance(expr, ast.Name) else ast.unparse(expr)
        for slot, stmt in zip(kwargs["slots"], fn.body, strict=True):
            call = stmt.value
            fields = [instantiate(arg) for arg in call.args]
            fields.extend(f"{kw.arg}={instantiate(kw.value)}" for kw in call.keywords)
            assert slot not in assigned
            assigned[slot] = f"{call.func.id}({', '.join(fields)})"
    primitives = iter(remaining)
    return "\n".join(assigned[i] if i in assigned else next(primitives)
                     for i in range(len(remaining) + len(assigned)))


def main() -> None:
    with open(os.path.join(PILOT, "models.jsonl")) as source:
        models = [json.loads(line) for line in source]
    with open(os.path.join(DATA, "part_names.json")) as source:
        vocabulary = {stem: i for i, stem in enumerate(json.load(source))}
    programs, groups = {}, defaultdict(list)
    for model in models:
        i = model["sft_row"]
        programs[i] = read_program(os.path.join(PROGRAMS, f"sft_{i}.lego"))
        mine(i, programs[i], groups)
    signatures = sorted(key for key, matches in groups.items() if len({m.model for m in matches}) >= 2)
    macros = [generalize(f"m{i:02}", sig, groups[sig]) for i, sig in enumerate(signatures)]
    selected, uses, occupied = choose(macros, programs)
    os.makedirs(OUTPUT, exist_ok=True)
    definition_path = os.path.join(OUTPUT, "library.lego")
    with open(definition_path, "w") as out:
        out.writelines(m.definition for m in macros if m.name in selected)
    with open(definition_path) as source:
        definitions = {fn.name: fn for fn in ast.parse(source.read()).body}
    baseline = rewritten = 0
    with np.load(os.path.join(PILOT, "graphs.npz"), allow_pickle=False) as archive:
        graphs = dict(archive)
    for model in models:
        i, row = model["sft_row"], model["pilot_row"]
        lines = programs[i]
        baseline += sum(map(chars, lines))
        path = os.path.join(OUTPUT, f"sft_{i}.lego")
        with open(path, "w") as out:
            for line in uses[i] + [s for pos, s in enumerate(lines) if pos not in occupied[i]]:
                out.write(line + "\n")
        rewritten += os.path.getsize(path)
        with open(path) as source:
            rebuilt = interpret(expand(source.read().splitlines(), definitions), vocabulary)
        for field in SCHEMA:
            # (G+1,) int64 node/contact offsets; each slice retains original dtype and dimensions.
            offsets = graphs["edge_ptr" if field.startswith("edge_") else "node_ptr"]
            expected = graphs[field][offsets[row]:offsets[row+1]]
            actual = rebuilt[field]
            assert (actual.shape, actual.dtype, actual.tobytes()) == (expected.shape, expected.dtype, expected.tobytes()), (i, field)
    print(f"{len(models)} verified; {len(macros)} candidates; {len(selected)} selected; "
          f"{sum(map(len, uses.values()))} calls; {baseline=} {rewritten=} library={os.path.getsize(definition_path)}")
    for macro, sig in zip(macros, signatures):
        # Report the requested case only after selection.
        if sorted(sig[0]) == ["32028", "32028", "3795"]:
            print(macro.definition, "Selected:", macro.name in selected)
            for m, call in macro.calls:
                print(m.model, call, "primitive bytes", sum(chars(programs[m.model][s]) for s in m.slots),
                      "call bytes", chars(call), "used", call in uses[m.model])
            print("definition bytes", len(macro.definition.encode()))


if __name__ == "__main__":
    main()
