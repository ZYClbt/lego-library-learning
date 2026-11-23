"""Fit paired-placement macros on the SFT pilot and evaluate their frozen definitions."""
import ast
import csv
import hashlib
import io
import itertools
import json
import lzma
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from bricknet_dsl import DATA, PILOT, SCHEMA, encode, interpret
from evaluate_library import RESULTS, Template, opportunities
from learn_components import OUTPUT, arguments, chars, expand

OUT = os.path.join(DATA, "paired_rules")


@dataclass
class Instance:
    nodes: tuple
    slots: tuple
    values: tuple


def pairs(lines: list[str]) -> dict:
    parts, adjacent = {}, defaultdict(lambda: defaultdict(list))
    for slot, line in enumerate(lines):
        op, args, kw = arguments(line)
        if op == "part":
            node, stem = args
            parts[node] = (slot, stem, kw["color"])
            continue
        a, pa, b, pb, kind = args
        yaw = kw.get("yaw", 0.0)
        usable = kind == "stud" and not (kw.keys() - {"yaw"})
        for center, child, pc, pk, direction in ((a,b,pa,pb,0), (b,a,pb,pa,1)):
            adjacent[center][child].append((direction, pk, pc, yaw, slot, usable))
    result = defaultdict(list)
    for base, neighbors in adjacent.items():
        for left, right in itertools.combinations(sorted(neighbors), 2):
            if right in adjacent[left] or parts[left][1] != parts[right][1]:
                continue
            arms = [sorted(neighbors[n]) for n in (left, right)]
            def interface(arm: list) -> list:
                return [(d, port, round(math.degrees(yaw) % 360, 1) % 360)
                        for d, port, _, yaw, _, _ in arm]
            if not all(e[-1] for arm in arms for e in arm) or interface(arms[0]) != interface(arms[1]):
                continue
            nodes = (base, left, right)
            values = [v for n in nodes for v in parts[n][1:]]
            slots = [parts[n][0] for n in nodes]
            for arm in arms:
                for _, child_port, base_port, yaw, slot, _ in arm:
                    values.extend((base_port, child_port, yaw))
                    slots.append(slot)
            family = tuple(edge[0] for edge in arms[0])
            result[family].append(Instance(nodes, tuple(slots), tuple(values)))
    return result


@dataclass
class Rule:
    family: tuple
    name: str
    definition: str
    expressions: list
    columns: list

    def option(self, instance: Instance, lines: list[str]):
        values = tuple(map(repr, instance.values))
        bindings = {self.expressions[i]: values[i] for i in self.columns}
        if any(bindings.get(expr, expr) != value for expr, value in zip(self.expressions, values)):
            return None
        args = [*map(repr, instance.nodes), *bindings.values()]
        call = f"{self.name}({', '.join(args)}, slots={instance.slots!r})"
        return sum(chars(lines[s]) for s in instance.slots) - chars(call), self.name, call, instance.slots


def fit_rule(name: str, family: tuple, instances: list[Instance]) -> Rule:
    # Repeated columns share an argument; identical literal columns are baked into the body.
    columns, expressions, varying = [], [], {}
    for i, raw in enumerate(zip(*(instance.values for instance in instances))):
        values = tuple(map(repr, raw))
        if len(set(values)) == 1:
            expressions.append(values[0])
        else:
            if values not in varying:
                varying[values] = f"v{i}"
                columns.append(i)
            expressions.append(varying[values])
    handles = ["base", "first", "second"]
    parameters = handles + list(varying.values())
    body = [f"def {name}({', '.join(parameters)}):"]
    for j, node in enumerate(handles):
        body.append(f"    part({node}, {expressions[2*j]}, color={expressions[2*j+1]})")
    contacts = iter(expressions[6:])
    for child in handles[1:]:
        for direction in family:
            bp, cp, yaw = next(contacts), next(contacts), next(contacts)
            endpoints = ("base", bp, child, cp) if direction == 0 else (child, cp, "base", bp)
            body.append(f"    connect({', '.join(endpoints)}, 'stud', yaw={yaw})")
    return Rule(family, name, "\n".join(body)+"\n", expressions, columns)


def pack(options: list) -> tuple:
    occupied, calls = set(), []
    for gain, name, call, slots in sorted(options, key=lambda o: (-o[0], o[1], o[2])):
        if gain > 0 and not occupied.intersection(slots):
            occupied.update(slots)
            calls.append((name, call, gain))
    return calls, occupied


def corpus(path: str, rows: list[int], stems: list[str], fixed: list) -> list:
    with open(path, "rb") as raw:
        source = io.BytesIO(lzma.decompress(raw.read())) if path.endswith(".xz") else raw
        with np.load(source, allow_pickle=False) as archive:
            arrays = dict(archive)
    records = []
    for row in rows:
        graph = {}
        for field in SCHEMA:
            # (G+1,) int64 offsets into concatenated node/contact arrays.
            ptr = arrays["edge_ptr" if field.startswith("edge_") else "node_ptr"]
            graph[field] = arrays[field][ptr[row]:ptr[row+1]]
        lines = [ast.unparse(s) for s in ast.parse(encode(graph, stems)).body]
        records.append((row, graph, lines, pairs(lines), opportunities(lines, fixed)))
    return records


def options_for(rule: Rule, groups: dict, lines: list[str]) -> list:
    return [opt for instance in groups.get(rule.family, [])
            if (opt := rule.option(instance, lines)) is not None]


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(DATA, "part_names.json")) as source:
        stems = list(json.load(source))
    vocab = {s:i for i,s in enumerate(stems)}
    with open(os.path.join(OUTPUT, "library.lego")) as source:
        old = source.read()
    assert hashlib.sha256(old.encode()).hexdigest() == "cadf0bd13d8a6ce30072a28f9e880d4a14471752be70e354c193fb6a4f36482f"
    fixed = [Template.parse(fn) for fn in ast.parse(old).body]
    train = corpus(os.path.join(PILOT, "graphs.npz"), list(range(80)), stems, fixed)
    groups, support = defaultdict(list), Counter()
    for _, _, _, matches, _ in train:
        for family, instances in matches.items():
            groups[family].extend(instances)
            support[family] += 1
    candidates = [fit_rule(f"pair{i}", family, groups[family])
                  for i, family in enumerate(sorted(groups)) if support[family] >= 2]
    # Forward selection charges each definition once and accounts for displaced fixed calls.
    current = [record[-1].copy() for record in train]
    selected = []
    def gross(options: list) -> int:
        return sum(c[2] for c in pack(options)[0])
    while candidates:
        previous = sum(map(gross, current))
        gains = []
        for rule in candidates:
            updated = [opts + options_for(rule, record[3], record[2]) for opts, record in zip(current, train)]
            gains.append(sum(map(gross, updated)) - previous - len(rule.definition.encode()))
        if max(gains) <= 0:
            break
        rule = candidates.pop(gains.index(max(gains)))
        selected.append(rule)
        for opts, record in zip(current, train):
            opts.extend(options_for(rule, record[3], record[2]))
    new = "".join(r.definition for r in selected)
    with open(os.path.join(OUT, "paired.lego"), "w") as out:
        out.write(new)
    print("Frozen variants:", [(r.name, r.family) for r in selected], "definition bytes:", len(new.encode()))
    with open(os.path.join(RESULTS, "models.csv")) as source:
        reference = list(csv.DictReader(source))
    val = corpus(os.path.join(DATA, "val.npz.xz"), [int(r["val_row"]) for r in reference], stems, fixed)
    for split, records in (("sft",train), ("val",val)):
        for method, library in (("fixed",old), ("paired",new), ("combined",old+new)):
            defs = {fn.name:fn for fn in ast.parse(library).body}
            totals, counts = Counter(), Counter()
            with open(os.path.join(OUT, f"{split}_{method}.csv"), "w", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["row","primitive_bytes","rewritten_bytes","calls","paired_calls"])
                for index,(row,graph,lines,matches,old_opts) in enumerate(records):
                    opts = old_opts.copy() if method != "paired" else []
                    if method != "fixed":
                        for rule in selected:
                            opts.extend(options_for(rule, matches, lines))
                    calls, taken = pack(opts)
                    rewritten = [c[1] for c in calls] + [line for i,line in enumerate(lines) if i not in taken]
                    baseline, size = sum(map(chars,lines)), sum(map(chars,rewritten))
                    rebuilt = interpret(expand(rewritten,defs),vocab)
                    for field, original in graph.items():
                        actual = rebuilt[field]
                        assert (actual.shape,actual.dtype,actual.tobytes()) == (original.shape,original.dtype,original.tobytes()), (split,method,row,field)
                    if split == "val" and method == "fixed":
                        assert size == int(reference[index]["rewritten_bytes"]) and baseline == int(reference[index]["primitive_bytes"])
                    counts.update(c[0] for c in calls)
                    paired_calls = sum(c[0].startswith("pair") for c in calls)
                    writer.writerow([row,baseline,size,len(calls),paired_calls])
                    totals.update(dict(baseline=baseline,covered=int(bool(calls)),calls=len(calls),rewritten=size,paired_calls=paired_calls))
            print(split,method,dict(totals),"net",totals["baseline"]-totals["rewritten"]-len(library.encode()),"calls",dict(counts))


if __name__ == "__main__":
    main()
