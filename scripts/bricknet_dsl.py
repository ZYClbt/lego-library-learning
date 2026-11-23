"""Encode pilot graphs as literal part/connect calls and interpret the saved programs."""
import ast
import json
import os

import numpy as np

DATA = "data/bricknet"
PILOT = os.path.join(DATA, "pilot")
PROGRAMS = os.path.join(PILOT, "programs")
KINDS = ("stud", "hole", "hinge", "fixed", "ball", "axle")
# Per graph: N nodes, E contacts. Scalar fields have shape (N,) or (E,).
# edge_idx is (E, 4) int32: node A, port A, node B, port B.
# edge_rot is (E, 3) float64: BrickNet's joint rotation parameters.
SCHEMA = {
    "part_ids": (np.int32, ()), "colors": (np.int32, ()),
    "edge_idx": (np.int32, (4,)), "edge_kind": (np.uint8, ()),
    "edge_yaw": (np.float64, ()), "edge_flip": (np.bool_, ()),
    "edge_rot": (np.float64, (3,)),
}


def encode(graph: dict[str, np.ndarray], stems: list[str]) -> str:
    lines = []
    for node, (part_id, color) in enumerate(zip(graph["part_ids"], graph["colors"])):
        lines.append(f'part("p{node}", "{stems[part_id]}", color={color})')
    lines.append("")
    for i, (a, port_a, b, port_b) in enumerate(graph["edge_idx"]):
        kind = KINDS[graph["edge_kind"][i]]
        parameters = []
        # repr preserves binary64 precision, including the sign of negative zero.
        yaw = repr(float(graph["edge_yaw"][i]))
        if yaw != "0.0":
            parameters.append(f"yaw={yaw}")
        if graph["edge_flip"][i]:
            parameters.append("flip=True")
        rotation = tuple(map(float, graph["edge_rot"][i]))
        if repr(rotation) != "(0.0, 0.0, 0.0)":
            parameters.append(f"rot={rotation!r}")
        args = [f'"p{a}"', str(port_a), f'"p{b}"', str(port_b), f'"{kind}"', *parameters]
        lines.append(f"connect({', '.join(args)})")
    return "\n".join(lines) + "\n"


def interpret(program: str, part_ids: dict[str, int]) -> dict[str, np.ndarray]:
    fields = {name: [] for name in SCHEMA}
    handles: dict[str, int] = {}

    def part(handle: str, stem: str, *, color: int) -> None:
        if handle in handles:
            raise ValueError(f"Duplicate part handle: {handle}")
        handles[handle] = len(handles)
        fields["part_ids"].append(part_ids[stem])
        fields["colors"].append(color)

    def connect(a: str, port_a: int, b: str, port_b: int, kind: str, *,
                yaw: float = 0.0, flip: bool = False,
                rot: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        fields["edge_idx"].append((handles[a], port_a, handles[b], port_b))
        fields["edge_kind"].append(KINDS.index(kind))
        fields["edge_yaw"].append(yaw)
        fields["edge_flip"].append(flip)
        fields["edge_rot"].append(rot)

    operations = {"part": part, "connect": connect}
    for statement in ast.parse(program).body:
        if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Name)):
            raise ValueError(f"Expected a DSL call at line {statement.lineno}")
        call = statement.value
        args = [ast.literal_eval(arg) for arg in call.args]
        kwargs = {arg.arg: ast.literal_eval(arg.value) for arg in call.keywords}
        operations[call.func.id](*args, **kwargs)
    return {name: np.asarray(fields[name], dtype=dtype).reshape((-1, *tail))
            for name, (dtype, tail) in SCHEMA.items()}


def main() -> None:
    with open(os.path.join(DATA, "part_names.json")) as source:
        stems = list(json.load(source))
    vocabulary = {stem: i for i, stem in enumerate(stems)}
    with open(os.path.join(PILOT, "models.jsonl")) as source:
        models = [json.loads(line) for line in source]
    with np.load(os.path.join(PILOT, "graphs.npz"), allow_pickle=False) as source:
        graphs = dict(source)
    assert set(graphs) == set(SCHEMA) | {"node_ptr", "edge_ptr"}
    assert len(graphs["node_ptr"]) == len(graphs["edge_ptr"]) == len(models) + 1
    os.makedirs(PROGRAMS, exist_ok=True)
    recovered = {key: [] for key in graphs}
    recovered["node_ptr"] = [0]
    recovered["edge_ptr"] = [0]
    for row, model in enumerate(models):
        assert row == model["pilot_row"]
        graph = {}
        for field in SCHEMA:
            offsets = graphs["edge_ptr" if field.startswith("edge_") else "node_ptr"]
            graph[field] = graphs[field][offsets[row]:offsets[row + 1]]
        path = os.path.join(PROGRAMS, f"sft_{model['sft_row']}.lego")
        with open(path, "w") as output:
            output.write(encode(graph, stems))
        with open(path) as source:
            rebuilt = interpret(source.read(), vocabulary)
        for field, array in rebuilt.items():
            recovered[field].append(array)
        for pointer, field in (("node_ptr", "part_ids"), ("edge_ptr", "edge_idx")):
            recovered[pointer].append(recovered[pointer][-1] + len(rebuilt[field]))
    batch = {field: np.concatenate(values) for field, values in recovered.items() if field in SCHEMA}
    for pointer in ("node_ptr", "edge_ptr"):
        batch[pointer] = np.asarray(recovered[pointer], dtype=np.int64)
    for name, expected in graphs.items():
        actual = batch[name]
        if (actual.dtype != expected.dtype or actual.shape != expected.shape
                or actual.tobytes() != expected.tobytes()):
            raise ValueError(f"Round-trip mismatch in {name}")
    np.savez_compressed(os.path.join(PILOT, "reconstructed.npz"), **batch)
    print(f"Verified {len(models)} programs, {len(batch['part_ids'])} parts, "
          f"{len(batch['edge_idx'])} contacts and {len(batch)} arrays.")


if __name__ == "__main__":
    main()
