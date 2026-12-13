"""Ordered training programs and library output shared by the three adapters."""
from collections.abc import Iterator
from pathlib import Path

from src.wire import graph_fields

UPSTREAM = Path(".cache/upstream")
OUTPUT = Path(".cache/baselines")
KINDS = ("stud", "hole", "hinge", "fixed", "ball", "axle")
Statement = tuple[str, tuple, dict]


def statements(graph: dict, stems: list[str]) -> Iterator[Statement]:
    nodes, edges = graph_fields(graph)
    for i, (part, color) in enumerate(nodes):
        yield "part", (f"p{i}", stems[part]), {"color": color}
    for a, pa, b, pb, kind, yaw, flip, rot in edges:
        fields = {}
        # The ordered DSL omits positive zero but retains negative zero.
        if repr(yaw) != "0.0":
            fields["yaw"] = yaw
        if flip:
            fields["flip"] = True
        if repr(rot) != "(0.0, 0.0, 0.0)":
            fields["rot"] = rot
        yield "connect", (f"p{a}", pa, f"p{b}", pb, KINDS[kind]), fields


def programs() -> Iterator[list[Statement]]:
    from src.data import STEMS, study_graphs

    for graph in study_graphs("train").values():
        yield list(statements(graph, STEMS))


def render(tree: str | tuple) -> str:
    if isinstance(tree, str):
        return "arg" + tree[1:] if tree.startswith("#") else tree
    head, *args = tree
    if head == "tuple3":
        return "(" + ", ".join(map(render, args)) + ")"
    fields = []
    for arg in args:
        if isinstance(arg, tuple) and len(arg) == 2 and arg[0] in {"color", "yaw", "flip", "rot"}:
            fields.append(f"{arg[0]}={render(arg[1])}")
        else:
            fields.append(render(arg))
    return f"{render(head)}({', '.join(fields)})"


def save(name: str, text: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / name).write_text(text)
    print("Wrote", OUTPUT / name)


def definition(name: str, arity: int, body: str | tuple) -> str:
    args = ", ".join(f"arg{i}" for i in range(arity))
    return f"def {name}({args}):\n    return {render(body)}\n"
