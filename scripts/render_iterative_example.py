"""Illustrate the frozen L3_054 call tree and all five verified SFT placements."""
import argparse
import ast
import os
import re
import tempfile
from collections import Counter

import numpy as np
from bricknet import decode_graph, load_graphs
from PIL import Image, ImageDraw

import render_cohort_gallery as renderer
from bricknet_dsl import DATA
from component_subset import arrays, get_graph
from evaluate_library import Template
from iterative_components import OUT, read
from nested_components import index_components

PALETTE = dict(
    g02=(35, 146, 133),
    g660=(222, 132, 47),
    g673=(156, 96, 173),
    g1061=(60, 117, 189),
    g651=(190, 157, 43),
)
BACKGROUND = "#fafafa"
INK = "#213445"


def data():
    metrics = read(os.path.join(OUT, "metrics.json"))
    archive = arrays("sft")
    stems = list(read(os.path.join(DATA, "part_names.json")))
    with open("results/large_methods/graph_prefix.lego") as f:
        lower = f.read()
    with open(os.path.join(OUT, "library.lego")) as f:
        upper = f.read()
    templates = [
        Template.parse(fn) for fn in ast.parse(lower).body if fn.name in PALETTE
    ]
    defs = {fn.name: fn for fn in ast.parse(upper).body}

    def leaves(name):
        if name in PALETTE:
            return [name]
        return [
            leaf
            for stmt in defs[name].body
            if stmt.value.func.id != "connect"
            for leaf in leaves(stmt.value.func.id)
        ]

    order = leaves("L3_054")
    assert order == ["g673", "g02", "g660", "g1061", "g651"]
    witnesses = read("results/nested_components/witnesses.json")
    rows = []
    raw = []
    colors = []
    for split in ("train", "additional_sft"):
        for row in metrics[split]["3"]["model_rows"]["L3_054"]:
            graph = get_graph(archive, row)
            parts = {}
            for name in ("h007", "h010", "h009"):
                record = witnesses[split]["examples"][name][str(row)]
                for child, nodes in zip(record["children"], record["nodes"]):
                    if child in parts:
                        assert parts[child] == nodes
                    parts[child] = nodes
            _, units, _ = index_components(graph, stems, templates)
            chosen = {u.name: u for u in units if list(u.nodes) == parts[u.name]}
            args = sum((chosen[c].args for c in order), ())
            nodes = sum((parts[c] for c in order), [])
            assert len(nodes) == len(set(nodes)) == 42
            # Verify the exact placement by expanding the saved parent function.
            emitted = []
            env = {
                "part": lambda h, s, color: emitted.append(("p", h, s, color)),
                "connect": lambda a, p, b, q, k, yaw=0.0: emitted.append(
                    ("c", a, p, b, q, k, repr(yaw))
                ),
            }
            exec(lower + "\n" + upper, env)
            env["L3_054"](*args)
            expected = [
                ("p", f"p{n}", stems[graph["part_ids"][n]], int(graph["colors"][n]))
                for n in nodes
            ]
            for i, (a, p, b, q) in enumerate(graph["edge_idx"]):
                if a in nodes and b in nodes:
                    assert (
                        graph["edge_kind"][i] == 0
                        and not graph["edge_flip"][i]
                        and not graph["edge_rot"][i].any()
                    )
                    expected.append(
                        (
                            "c",
                            f"p{a}",
                            int(p),
                            f"p{b}",
                            int(q),
                            "stud",
                            repr(float(graph["edge_yaw"][i])),
                        )
                    )
            assert Counter(emitted) == Counter(expected)
            rows.append(row)
            raw.append(graph)
            colors.append(parts)
    with tempfile.TemporaryFile() as tmp:
        np.savez(
            tmp,
            node_ptr=np.r_[0, np.cumsum([len(g["part_ids"]) for g in raw])],
            edge_ptr=np.r_[0, np.cumsum([len(g["edge_idx"]) for g in raw])],
            **{k: np.concatenate([g[k] for g in raw]) for k in raw[0]},
        )
        tmp.seek(0)
        graphs = load_graphs(tmp)
    return list(zip(rows, graphs, colors))


def panel(item, children, size, isolated=True, reverse=False, original_palette=None):
    _, graph, parts = item
    colors = {n: PALETTE[c] for c in children for n in parts[c]}
    mats = np.asarray(decode_graph(graph))
    mats = np.linalg.inv(mats[parts["g02"][0]]) @ mats
    view = renderer.projection.copy()
    if reverse:
        view = np.diag([-1, 1, -1]) @ view
    if original_palette is not None:
        colors = {n: original_palette[c] for n, c in enumerate(graph.colors)}
    return renderer.render(
        graph,
        colors,
        colors,
        size,
        isolated,
        transforms=mats,
        view=view,
    )


def label(draw, x, y, text, size=22, bold=False, color=INK):
    draw.text((x, y), text, font=renderer.font(size, bold), fill=color, anchor="mt")


def hierarchy(item):
    canvas = Image.new("RGB", (1300, 1000), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    centers = [140, 390, 650, 910, 1160]
    for x, c in zip(centers, PALETTE):
        label(draw, x, 42, f"{c}  ·  {len(item[2][c])} bricks", 23, True, PALETTE[c])
        canvas.paste(panel(item, [c], 200), (x - 100, 76))

    def branch(a, b, y, mid, dest):
        col = "#7f929c"
        for x in (a, b):
            draw.line((x, y, x, y + 15), fill=col, width=3)
        draw.line((a, y + 15, b, y + 15), fill=col, width=3)
        draw.line((mid, y + 15, mid, dest - 7), fill=col, width=3)
        draw.polygon([(mid - 6, dest - 9), (mid + 6, dest - 9), (mid, dest)], fill=col)

    branch(140, 390, 280, 265, 330)
    branch(910, 1160, 280, 1035, 330)
    draw.line((650, 280, 650, 625), fill=PALETTE["g673"], width=3)
    for x, name, children in [
        (265, "h007", ["g02", "g660"]),
        (1035, "h010", ["g1061", "g651"]),
    ]:
        label(
            draw,
            x,
            340,
            name + "  ·  " + str(sum(len(item[2][c]) for c in children)) + " bricks",
            25,
            True,
        )
        canvas.paste(panel(item, children, 225), (x - 112, 380))
    branch(265, 1035, 610, 650, 659)
    label(draw, 650, 667, "L3_054  ·  42 bricks", 30, True)
    for x, reverse, title in [(440, False, "Front view"), (860, True, "Reverse view")]:
        canvas.paste(panel(item, PALETTE, 245, reverse=reverse), (x - 122, 708))
        label(draw, x, 958, title, 19)
    canvas.save(os.path.join(OUT, "L3_054_layers.png"))


def models(items, original_palette):
    canvas = Image.new("RGB", (1520, 665), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    for i, (row, graph, parts) in enumerate(items):
        x = 152 + i * 304
        title = "Train" if i < 3 else "Additional SFT"
        label(draw, x, 18, f"{title}  #{row}", 19, True)
        label(draw, x, 54, f"{len(graph.part_ids)} bricks", 20)
        canvas.paste(
            panel(items[i], PALETTE, 268, False, original_palette=original_palette),
            (x - 134, 90),
        )
        canvas.paste(panel(items[i], PALETTE, 268, False), (x - 134, 372))
    draw.line((12, 365, 1508, 365), fill="#c3cdd0", width=2)
    draw.line((912, 12, 912, 642), fill="#c3cdd0", width=2)
    canvas.save(os.path.join(OUT, "L3_054_models.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_dir")
    parser.add_argument("ldconfig", help="Official LDraw LDConfig.ldr color table")
    args = parser.parse_args()
    renderer.mesh_dir = args.mesh_dir
    with open(args.ldconfig) as source:
        original_palette = {
            int(code): tuple(bytes.fromhex(rgb))
            for code, rgb in re.findall(
                r"CODE\s+(\d+)\s+VALUE #([A-Fa-f0-9]{6})", source.read()
            )
        }
    items = data()
    hierarchy(items[0])
    models(items, original_palette)
    print([(row, len(g.part_ids)) for row, g, _ in items])
