"""Align the two frozen eight-brick functions; encode, replay and render their shared core."""
import argparse
import ast
import inspect
import itertools
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from bricknet import decode_graph
from bricknet.graph import _part_info

from bricknet_dsl import DATA, interpret
from component_subset import arrays, get_graph
from evaluate_library import Template
from iterative_components import read
from nested_components import index_components
from render_iterative_example import PALETTE, data, renderer

OUT = "results/rotation_core"
NAMES = ("g1061", "g673")
TOL = 0.001


def poses(graph, parts):
    mats = np.asarray(decode_graph(graph))
    return np.linalg.inv(mats[parts["g02"][0]]) @ mats


def vertices(graph, nodes, mats):
    return [
        np.unique(
            renderer.mesh(renderer.catalog[graph.part_ids[n]]).reshape(-1, 3), axis=0
        )
        @ mats[n, :3, :3].T
        + mats[n, :3, 3]
        for n in nodes
    ]


def discover(item):
    _, g, parts = item
    a, b = (parts[k] for k in NAMES)
    mats = poses(g, parts)
    va, vb = (vertices(g, ns, mats) for ns in (a, b))
    center = lambda v: (v.min(0) + v.max(0)) / 2
    ca, cb = map(np.array, ([center(v) for v in va], [center(v) for v in vb]))
    same = [
        (i, j)
        for i, j in itertools.product(range(8), repeat=2)
        if g.part_ids[a[i]] == g.part_ids[b[j]]
    ]
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            R = np.eye(3)[list(perm)] * np.array(signs)[:, None]
            if np.linalg.det(R) < 0:
                continue
            for i, j in same:
                t = cb[j] - R @ ca[i]
                plausible = [
                    (k, l) for k, l in same if np.max(abs(R @ ca[k] + t - cb[l])) < TOL
                ]
                if best and len(plausible) < len(best[1]):
                    continue
                matches = []
                for k, l in plausible:
                    w = va[k] @ R.T + t
                    error = max(
                        cKDTree(w).query(vb[l])[0].max(),
                        cKDTree(vb[l]).query(w)[0].max(),
                    )
                    if error < TOL:
                        matches.append((k, l))
                # No ambiguous centers for these two functions.
                assert (
                    len(set(k for k, l in matches))
                    == len(set(l for k, l in matches))
                    == len(matches)
                )
                key = (len(matches), -np.linalg.norm(t))
                if best is None or key > best[0]:
                    best = (key, matches, R, t)
    _, mapping, R, t = best
    assert np.allclose(t, 0, atol=TOL)
    return mapping, R, np.zeros(3)


def templates_and_tables():
    with open("results/large_methods/graph_prefix.lego") as f:
        source = f.read()
    defs = {f.name: f for f in ast.parse(source).body}
    tables = []
    for name in NAMES:
        t = Template.parse(defs[name])
        colors = [t.parameters.index(e.id) for e in t.colors]
        edges = [[a, p, b, q, ast.literal_eval(y)] for a, p, b, q, y in t.contacts]
        assert edges == sorted(edges)
        tables.append([t.stems, colors, edges])
    original = "".join(
        ast.get_source_segment(source, defs[name]) + "\n" for name in NAMES
    )
    return tables, original, defs


def factoring(tables, mapping, R):
    A, B = tables
    ai = [i for i, j in mapping]
    bi = [j for i, j in mapping]
    edges = [
        [ai.index(i), p, ai.index(j), q, y]
        for i, p, j, q, y in A[2]
        if i in ai and j in ai
    ]
    sides = []
    for table, ids in zip(tables, (ai, bi)):
        ns, colors, contacts = table
        patches = []
        extra = []
        for i, p, j, q, y in contacts:
            if i not in ids or j not in ids:
                extra.append([i, p, j, q, y])
                continue
            indices = [
                k
                for k, e in enumerate(edges)
                if (e[0], e[2]) == (ids.index(i), ids.index(j))
            ]
            assert len(indices) == 1
            k = indices[0]
            for field, value in ((1, p), (3, q), (4, y)):
                if repr(value) != repr(edges[k][field]):
                    patches.append([k, field, value])
        sides.append(
            [ids, colors, [s for i, s in enumerate(ns) if i not in ids], extra, patches]
        )
    assert np.array_equal(R, np.diag([-1, 1, -1]))
    return [[A[0][i] for i in ai], edges, sides]


# These functions are also serialized verbatim as charged, stand-alone executable code.
def emit_template(nodes, colors, stems, palette, edges):
    for n, s, c in zip(nodes, stems, palette):
        part(n, s, color=colors[c])
    for i, p, j, q, y in edges:
        connect(nodes[i], p, nodes[j], q, "stud", yaw=y)


def place_core(y_quarters, nodes, colors):
    # A rigid turn preserves local graph incidence. Apply the frame-specific port/yaw patch.
    ids, palette, extra, residual, patches = sides[{0: 0, 2: 1}[y_quarters]]
    stems = [None] * len(nodes)
    for i, s in zip(ids, core_parts):
        stems[i] = s
    rest = iter(extra)
    for i, s in enumerate(stems):
        if s is None:
            stems[i] = next(rest)
    edges = [list(e) for e in core_edges]
    for index, field, value in patches:
        edges[index][field] = value
    edges = [[ids[i], p, ids[j], q, y] for i, p, j, q, y in edges]
    emit_template(nodes, colors, stems, palette, sorted(edges + residual))


def compact(obj):
    return json.dumps(obj, separators=(",", ":"))


def source_for(tables, factored, turns, defs):
    # Charge the same text format, callback ABI and stored ordering for both table programs.
    direct = inspect.getsource(emit_template) + "\n"
    shared = direct + inspect.getsource(place_core) + "\n"
    direct += "tables=" + compact(tables) + "\n"
    shared += "core_parts,core_edges,sides=" + compact(factored) + "\n"
    for i, name in enumerate(NAMES):
        params = [v.arg for v in defs[name].args.args]
        header = "def " + name + "(" + ", ".join(params) + "):\n    "
        args = "(" + ", ".join(params[:8]) + "), (" + ", ".join(params[8:]) + ")"
        direct += header + f"emit_template({args}, *tables[{i}])\n"
        shared += header + f"place_core({turns[i]}, {args})\n"
    return direct, shared


def physical_check(item, mapping, R, t):
    _, g, parts = item
    mats = poses(g, parts)
    an, bn = (parts[k] for k in NAMES)
    va, vb = (vertices(g, ns, mats) for ns in (an, bn))
    pairs = {an[i]: bn[j] for i, j in mapping}
    other = set(pairs.values())

    def position(n, p):
        frame = _part_info(g.part_ids[n]).frames[p]
        return (mats[n] @ frame)[:3, 3]

    max_error = 0
    for i, j in mapping:
        w = va[i] @ R.T + t
        max_error = max(
            max_error,
            cKDTree(w).query(vb[j])[0].max(),
            cKDTree(vb[j]).query(w)[0].max(),
        )
    b_edges = {
        (int(e["a"]), int(e["b"])): e
        for e in g.edges
        if e["a"] in other and e["b"] in other
    }
    tested = 0
    for e in g.edges:
        a, b = int(e["a"]), int(e["b"])
        if a not in pairs or b not in pairs:
            continue
        f = b_edges[pairs[a], pairs[b]]
        for n, key in ((a, "a_conn"), (b, "b_conn")):
            max_error = max(
                max_error,
                np.linalg.norm(
                    R @ position(n, e[key]) + t - position(pairs[n], f[key])
                ),
            )
        tested += 1
    assert tested == len(b_edges) == 7 and max_error < TOL
    return max_error


def verify_programs(items, source_pair):
    full = arrays("sft")
    stems = list(read(os.path.join(DATA, "part_names.json")))
    vocab = {s: i for i, s in enumerate(stems)}
    with open("results/large_methods/graph_prefix.lego") as f:
        lower = f.read()
    with open("results/iterative_components/library.lego") as f:
        upper = f.read()
    templates = [
        Template.parse(fn) for fn in ast.parse(lower).body if fn.name in PALETTE
    ]
    for row, _, parts in items:
        g = get_graph(full, row)
        lines, units, _ = index_components(g, stems, templates)
        chosen = {u.name: u for u in units if list(u.nodes) == parts[u.name]}
        records = []

        def part(n, s, color):
            records.append(f"part({n!r}, {s!r}, color={color!r})")

        def connect(a, p, b, q, k, yaw=0.0):
            kw = "" if repr(yaw) == "0.0" else f", yaw={yaw!r}"
            records.append(f"connect({a!r}, {p}, {b!r}, {q}, {k!r}{kw})")

        args = sum(
            (chosen[n].args for n in ("g673", "g02", "g660", "g1061", "g651")), ()
        )
        lookup = {s: i for i, s in enumerate(lines)}
        for override in ("", *source_pair):
            env = dict(part=part, connect=connect)
            exec(lower + "\n" + upper + "\n" + override, env)
            records.clear()
            env["L3_054"](*args)
            if not override:
                old = records.copy()
                slots = [lookup[s] for s in old]
                assert len(set(slots)) == len(slots)
            assert records == old
            rebuilt_lines = lines.copy()
            for slot, line in zip(slots, records):
                rebuilt_lines[slot] = line
            rebuilt = interpret("\n".join(rebuilt_lines), vocab)
            assert all(
                (v.shape, v.dtype, v.tobytes())
                == (rebuilt[k].shape, rebuilt[k].dtype, rebuilt[k].tobytes())
                for k, v in g.items()
            )


def draw(item, mapping, R, t):
    _, g, parts = item
    mats = poses(g, parts)
    rot = mats.copy()
    rot[:, :3, :3] = R @ mats[:, :3, :3]
    rot[:, :3, 3] = mats[:, :3, 3] @ R.T + t
    A, B = (parts[k] for k in NAMES)
    common_a = [A[i] for i, j in mapping]
    common_b = [B[j] for i, j in mapping]
    teal = (28, 147, 125)
    blue = PALETTE[NAMES[0]]
    purple = PALETTE[NAMES[1]]

    def img(ids, pal, transform):
        return renderer.render(g, ids, pal, 240, True, transforms=transform)

    panels = [
        ("g1061", "original orientation", img(A, blue, mats)),
        ("g673", "original orientation", img(B, purple, mats)),
        (
            "g1061 rotated",
            "green core + blue tile",
            img(A, {n: teal if n in common_a else blue for n in A}, rot),
        ),
        (
            "g673 aligned",
            "green core + purple grille",
            img(B, {n: teal if n in common_b else purple for n in B}, mats),
        ),
        ("Shared core", "7 bricks / 7 contacts", img(common_b, teal, mats)),
    ]
    sheet = Image.new("RGB", (1320, 330), "#fafafa")
    d = ImageDraw.Draw(sheet)
    for i, (name, note, pic) in enumerate(panels):
        cx = 132 + i * 264
        d.text(
            (cx, 12), name, font=renderer.font(22, True), anchor="mt", fill="#233745"
        )
        sheet.paste(pic, (cx - 120, 48))
        d.text((cx, 296), note, font=renderer.font(17), anchor="mt", fill="#344955")
    sheet.save(os.path.join(OUT, "alignment.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_dir")
    renderer.mesh_dir = parser.parse_args().mesh_dir
    os.makedirs(OUT, exist_ok=True)
    items = data()
    mapping, R, t = discover(items[0])
    errors = {
        item[0]: physical_check(item, mapping, R, t) for item in items
    }
    tables, old, defs = templates_and_tables()
    payload = factoring(tables, mapping, R)
    turns = [0, 2]
    direct, shared = source_for(tables, payload, turns, defs)
    verify_programs(items, (direct, shared))
    for name, body in [("direct_table.lego", direct), ("shared_core.lego", shared)]:
        with open(os.path.join(OUT, name), "w") as f:
            f.write(body)
    stats = dict(
        mapping=mapping,
        rotation=R.tolist(),
        translation=t.tolist(),
        mesh_and_connector_max_error_ldu=errors,
        corrected_fields=payload[2][1][-1],
        original_dsl_bytes=len(old.encode()),
        direct_executable_bytes=len(direct.encode()),
        shared_executable_bytes=len(shared.encode()),
        direct_payload_bytes=len(compact(tables).encode()),
        shared_payload_bytes=len(compact([*payload, turns]).encode()),
        verified_models=list(errors),
    )
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(stats, f, indent=2)
    draw(items[0], mapping, R, t)
    print(stats)


if __name__ == "__main__":
    main()
