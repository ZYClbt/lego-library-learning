"""Decode frozen DreamCoder field and one-contact functions under the binary DSL."""
import argparse
import ast
from collections import Counter
from functools import partial
import itertools
import struct

from streams import measure, save, w
from field_macros import FIELDS, ZERO_ROT, field_graph, field_value, literal, literal_edge, make_header
from bricknet_dsl import KINDS
from stitch_ordered import expand, parse, render, sexpr

TYPES = ("node", "port", "node", "port", "kind", "yaw", "flip", "rot")
DEFAULT = (0, 0, 0, 0, 0, bytes(8), False, ZERO_ROT)


def frozen_macros(path: str) -> list:
    with open(path) as source:
        functions = ast.parse(source.read()).body
    definitions, result = {}, []
    for function in functions:
        arity = len(function.args.args)
        assert len(function.body) == 1 and isinstance(function.body[0], ast.Return)
        tree = parse(sexpr(function.body[0].value))
        expanded = expand(tree, definitions, tuple(f"param{i}" for i in range(arity)))
        definitions[function.name] = arity, tree
        op, *args = expanded
        if op in FIELDS:
            assert arity == 0 and len(args) == 1
            value = ast.literal_eval(render(args[0]))
            if op == "yaw":
                value = struct.pack(">d", value)
            elif op == "rot":
                value = struct.pack(">ddd", *value)
            result.append((op, value))
            continue
        assert op == "connect"
        keywords = dict(args[5:])
        values = [*args[:5], keywords.get("yaw", "0.0"), keywords.get("flip", "False"),
                  keywords.get("rot", ("tuple3", "0.0", "0.0", "0.0"))]
        template = []
        for role, term in zip(TYPES, values, strict=True):
            if isinstance(term, str) and term.startswith("param"):
                template.append((True, int(term[5:])))
                continue
            value = ast.literal_eval(render(term))
            if role == "node":
                value = int(value.removeprefix("p"))
            elif role == "kind":
                value = KINDS.index(value)
            elif role == "yaw":
                value = struct.pack(">d", value)
            elif role == "rot":
                value = struct.pack(">ddd", *value)
            template.append((False, value))
        result.append((op, tuple(template)))
    return result


def atom(stream, role, value, n=None, library=None):
    if role == "node":
        return w.gamma(stream, value) if n is None else stream.code(value, w.width(n))
    if role == "port":
        return w.gamma(stream, value)
    if role == "kind":
        return stream.code(value, 3)
    return literal(stream, role, value) if library is None else field_value(stream, library, role, value)


def template_wire(stream, template=()):
    description = []
    for j, role in enumerate(TYPES):
        variable, value = template[j] if template else (False, DEFAULT[j])
        if stream.code(int(variable), 1):
            description.append((True, w.gamma(stream, value)))
        else:
            description.append((False, atom(stream, role, value)))
    return tuple(description)


def record_header(macros):
    fields = {role: [v for op, v in macros if op == role] for role in FIELDS}
    field_header = make_header(fields)
    templates = [v for op, v in macros if op == "connect"]

    def header(stream):
        result = field_header(stream)
        count = w.gamma(stream, len(templates))
        result["connect"] = [template_wire(stream, templates[i] if isinstance(stream, w.Writer) else ())
                             for i in range(count)]
        return result
    return header


def bindings(template, values):
    bound = {}
    for (variable, parameter), value in zip(template, values):
        if variable:
            if bound.setdefault(parameter, value) != value:
                return None
        elif parameter != value:
            return None
    return bound


def arguments(stream, n, library, template, assignment):
    out = []
    decoded = {}
    for j, (variable, key) in enumerate(template):
        if variable and key not in decoded:
            decoded[key] = atom(stream, TYPES[j], assignment.get(key, DEFAULT[j]), n, library)
        out.append(decoded[key] if variable else key)
    return (*out[:5], struct.unpack(">d", out[5])[0], out[6], struct.unpack(">ddd", out[7]))


def record_edge(stream, library, n, edge, on_call=None):
    templates = library["connect"]
    index, selected = 0, None
    if edge is not None and templates:
        values = (*edge[:5], struct.pack(">d", edge[5]), edge[6], struct.pack(">ddd", *edge[7]))
        for i, template in enumerate(templates):
            assignment = bindings(template, values)
            if assignment is None:
                continue
            if selected is None:
                raw = w.Writer()
                literal_edge(raw, library, n, edge)
                best = len(raw.data)
            payload = w.Writer()
            arguments(payload, n, library, template, assignment)
            size = len(payload.data) + w.width(len(templates))
            if size < best:
                index, selected, best = i, assignment, size
    if not templates or not stream.code(int(selected is not None), 1):
        return literal_edge(stream, library, n, edge)
    index = stream.code(index, w.width(len(templates)))
    if on_call is not None:
        on_call()
    return arguments(stream, n, library, templates[index], selected or {})


def score(split: str, macros: list) -> dict:
    calls = Counter()

    def body(stream, library, graph, row):
        def count_call():
            calls[row] += 1

        codec = partial(record_edge, on_call=count_call if isinstance(stream, w.Writer) else None)
        return field_graph(stream, library, graph, row, edge_codec=codec)

    metrics = measure(split, record_header(macros), body)
    return dict(metrics, contact_calls=calls.total(), models_with_contact_calls=len(calls))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    options = parser.parse_args()
    macros = frozen_macros(options.library)
    # The historical local proposer accepts at most three functions.
    subsets = [ids for k in range(len(macros)+1) for ids in itertools.combinations(range(len(macros)), k)]
    train_costs = [score("train", [macros[i] for i in ids])["total"] for ids in subsets]
    selected = subsets[train_costs.index(min(train_costs))]
    result = {"selected_native_indices": selected,
              "training_subsets": [{"indices": ids, "bits": bits} for ids, bits in zip(subsets, train_costs)]}
    for mode, active in [("all_frozen", macros), ("train_bit_selected", [macros[i] for i in selected])]:
        result[mode] = {split: score(split, active) for split in ("historical", "fresh")}
    save("dreamcoder_local", result)
