"""Ordered Stitch baseline. Each training task is a complete primitive LEGO program."""
import argparse
import ast
import csv
import io
import json
import lzma
import os
import re
import time
import sys
from collections import Counter

import numpy as np

from bricknet_dsl import DATA, PILOT, SCHEMA, encode, interpret
from evaluate_library import RESULTS

OUT = os.path.join(DATA, "stitch_ordered")
KEYWORDS = {"color", "yaw", "flip", "rot"}


def sexpr(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        fields = [sexpr(node.func)] + [sexpr(a) for a in node.args]
        fields.extend(f"({kw.arg} {sexpr(kw.value)})" for kw in node.keywords)
        return "(" + " ".join(fields) + ")"
    if isinstance(node, ast.Name):
        return "#" + node.id[3:] if re.fullmatch(r"arg\d+", node.id) else node.id
    if isinstance(node, ast.Tuple):
        return "(tuple3 " + " ".join(sexpr(a) for a in node.elts) + ")"
    return repr(ast.literal_eval(node))


def ordered(lines: list[str], tail: str = "nil") -> str:
    return "".join("(seq " + sexpr(ast.parse(line, mode="eval").body) + " " for line in lines) + tail + ")" * len(lines)


def parse(term: str):
    stack = [[]]
    for token in re.findall(r"\(|\)|[^()\s]+", term):
        if token == "(":
            stack.append([])
        elif token == ")":
            group = tuple(stack.pop())
            stack[-1].append(group)
        else:
            stack[-1].append(token)
    (root,), = stack
    return root


def render(tree) -> str:
    if isinstance(tree, str):
        return "arg" + tree[1:] if tree.startswith("#") else tree
    head, *args = tree
    if head == "tuple3":
        return "(" + ", ".join(map(render, args)) + ")"
    fields = []
    for arg in args:
        if isinstance(arg, tuple) and len(arg) == 2 and arg[0] in KEYWORDS:
            fields.append(f"{arg[0]}={render(arg[1])}")
        else:
            fields.append(render(arg))
    return render(head) + "(" + ", ".join(fields) + ")"


def program_text(tree) -> str:
    lines = []
    while isinstance(tree, tuple) and tree[0] == "seq" and len(tree) == 3:
        lines.append(render(tree[1]))
        tree = tree[2]
    if tree != "nil":
        lines.append("return " + render(tree))
    return "".join(s + "\n" for s in lines)


def read_text(text: str):
    lines = text.splitlines()
    tail = "nil"
    if lines and lines[-1].startswith("return "):
        tail = sexpr(ast.parse(lines.pop()[7:], mode="eval").body)
    return parse(ordered(lines, tail))


def expand(tree, library: dict, bindings: tuple = ()):
    if isinstance(tree, str):
        if tree.startswith("#"):
            return bindings[int(tree[1:])]
        if tree in library:
            arity, body = library[tree]
            assert arity == 0
            return expand(body, library)
        return tree
    name, *args = tree
    if isinstance(name, str) and name in library:
        arity, body = library[name]
        assert len(args) == arity
        return expand(body, library, tuple(expand(a, library, bindings) for a in args))
    return tuple(expand(a, library, bindings) for a in tree)


def load_rows(split: str, rows: list[int], stems: list[str], train_path=None):
    path = (train_path or os.path.join(PILOT, "graphs.npz")) if split == "train" else os.path.join(DATA, "val.npz.xz")
    with open(path, "rb") as raw:
        stream = io.BytesIO(lzma.decompress(raw.read())) if path.endswith(".xz") else raw
        with np.load(stream) as archive:
            arrays = dict(archive)
    graphs, programs, texts = [], [], []
    for row in rows:
        graph = {}
        for field in SCHEMA:
            # (G+1,) int64 node or contact offsets delimiting this graph.
            ptr = arrays["edge_ptr" if field.startswith("edge_") else "node_ptr"]
            graph[field] = arrays[field][ptr[row]:ptr[row+1]]
        lines = [ast.unparse(stmt) for stmt in ast.parse(encode(graph, stems)).body]
        term = ordered(lines)
        text = "".join(line + "\n" for line in lines)
        assert program_text(parse(term)) == text
        graphs.append(graph)
        programs.append(term)
        texts.append(text)
    return graphs, programs, texts


def main() -> None:
    import stitch_core as stitch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-graphs", help="Alternative training cohort NPZ")
    parser.add_argument("--output", default=OUT)
    config = parser.parse_args()
    if config.train_graphs:
        sys.setrecursionlimit(max(sys.getrecursionlimit(),15000))
    os.makedirs(config.output, exist_ok=True)
    with open(os.path.join(DATA, "part_names.json")) as source:
        stems = list(json.load(source))
    vocab = {s: i for i, s in enumerate(stems)}
    train = load_rows("train", list(range(80)), stems, config.train_graphs)
    started = time.monotonic()
    result = stitch.compress(train[1], iterations=13, max_arity=3, threads=1,
                             no_curried_bodies=True, no_curried_metavars=True)
    print("Training seconds:", round(time.monotonic()-started, 2), flush=True)
    defs = []
    for ab in result.abstractions:
        args = ", ".join("arg" + str(i) for i in range(ab.arity))
        defs.append(f"def {ab.name}({args}):\n    return {render(parse(ab.body))}\n")
    definition_text = "".join(defs)
    with open(os.path.join(config.output, "library.lego"), "w") as out:
        out.write(definition_text)
    # Read the charged representation back; the native Stitch term is not a free lookup table.
    functions = ast.parse(definition_text).body
    library = {fn.name: (len(fn.args.args), parse(sexpr(fn.body[0].value))) for fn in functions}
    with open(os.path.join(RESULTS, "models.csv")) as source:
        val_ids = [int(row["val_row"]) for row in csv.DictReader(source)]
    for split, ids, (graphs, terms, texts) in (
            ("train", range(80), train), ("val", val_ids, load_rows("val", val_ids, stems))):
        rewrite = stitch.rewrite(terms, result.abstractions)
        baseline = total = covered = 0
        counts = Counter()
        for row, graph, original, rewritten in zip(ids, graphs, texts, rewrite.rewritten, strict=True):
            tree = parse(rewritten)
            text = program_text(tree)
            # Validate all Stitch outputs, even those declined by the byte-based fallback.
            rebuilt = interpret(program_text(expand(read_text(text), library)), vocab)
            for field, values in graph.items():
                actual = rebuilt[field]
                assert (actual.dtype, actual.shape, actual.tobytes()) == (values.dtype, values.shape, values.tobytes()), (row,field)
            size = len(text.encode())
            raw = len(original.encode())
            if size < raw:
                counts.update(re.findall(r'\bfn_\d+\b', text))
                covered += 1
            baseline += raw
            total += min(raw, size)
        cost = len(definition_text.encode())
        print(split, "rows",len(graphs),"covered",covered,"baseline",baseline,"programs",total,
              "definitions",cost,"net",baseline-total-cost,"calls",dict(counts),
              "native costs",[(k,v) for k,v in rewrite.json.items() if k in ('original_cost','final_cost','compression_ratio')])
    print(definition_text)


if __name__ == "__main__":
    main()
