"""Score a frozen Stitch library of disjoint, closed field expressions after a native rewrite failure."""
import ast
from collections import Counter
import json
import os
import sys

from bricknet_dsl import DATA, interpret
from large_structure_methods import ARCHIVE, OUT
from stitch_ordered import expand, load_rows, parse, program_text, read_text, sexpr


def score(graphs, terms, texts, stems):
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 15000))
    directory = os.path.join(OUT, "stitch")
    with open(os.path.join(directory, "library.lego")) as src:
        definitions = src.read()
    vocab = {s: i for i, s in enumerate(stems)}
    library = {}
    for fn in ast.parse(definitions).body:
        body = parse(sexpr(fn.body[0].value))
        assert not fn.args.args and body[0] in {"yaw", "color", "flip", "rot"}
        library[fn.name] = (0, body)
    lookup = {body: name for name, (_, body) in library.items()}
    assert len(lookup) == len(library)
    counts = Counter()
    net, shortened, baseline = -len(definitions.encode()), 0, 0
    for g, term, raw in zip(graphs, terms, texts, strict=True):
        statements = []
        tail = parse(term)
        active = Counter()
        while tail != "nil":
            seq, stmt, tail = tail
            assert seq == "seq"
            # A bare macro name is positional in the serialized DSL. Preserve keyword order.
            fields = []
            keyword_seen = False
            for arg in stmt:
                if not keyword_seen and arg in lookup:
                    fields.append(lookup[arg])
                else:
                    fields.append(arg)
                    keyword_seen |= isinstance(arg, tuple) and arg[0] in {
                        "yaw",
                        "color",
                        "flip",
                        "rot",
                    }
            fields = tuple(fields)
            active.update(
                arg for arg in fields if isinstance(arg, str) and arg in library
            )
            statements.append(fields)
        rewritten = "nil"
        for stmt in reversed(statements):
            rewritten = ("seq", stmt, rewritten)
        encoded = program_text(rewritten)
        restored = program_text(expand(read_text(encoded), library))
        assert restored == raw
        rebuilt = interpret(restored, vocab)
        assert all(
            (a.dtype, a.shape, a.tobytes())
            == (rebuilt[k].dtype, rebuilt[k].shape, rebuilt[k].tobytes())
            for k, a in g.items()
        )
        baseline += len(raw.encode())
        saving = len(raw.encode()) - len(encoded.encode())
        if saving > 0:
            net += saving
            shortened += 1
            counts.update(active)
    summary = dict(
        verified=len(graphs),
        functions=len(library),
        mixed_signatures=0,
        net_bytes=net,
        models=shortened,
        baseline=baseline,
        calls=counts,
        rewrite="exact field substitution respecting keyword order, with whole-model primitive fallback",
    )
    return summary


def main():
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 15000))
    with open(os.path.join(DATA, "part_names.json")) as src:
        stems = list(json.load(src))
    summary = score(*load_rows("train", list(range(80)), stems, ARCHIVE), stems)
    with open(os.path.join(OUT, "stitch", "score.json"), "w") as out:
        json.dump(summary, out, indent=2)
    print(summary)


if __name__ == "__main__":
    main()
