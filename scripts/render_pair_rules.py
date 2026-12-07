"""Illustrate one selected held-out occurrence of each two-brick rule."""
import argparse
import ast
import json
import tempfile
from pathlib import Path

import numpy as np
from bricknet import decode_graph, load_graphs
from bricknet.graph import _part_info
from PIL import Image, ImageDraw

import render_cohort_gallery as renderer
from component_subset import arrays, get_graph
from induce_graph_rules import global_pack, load_records, offers, propose

ROOT = Path("results/induced_graph_rules")
TEAL, ORANGE = (28, 144, 130), (212, 116, 46)


def one_graph(raw):
    with tempfile.TemporaryFile() as f:
        np.savez(
            f,
            node_ptr=[0, len(raw["part_ids"])],
            edge_ptr=[0, len(raw["edge_idx"])],
            **raw,
        )
        f.seek(0)
        return load_graphs(f)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_dir")
    renderer.mesh_dir = parser.parse_args().mesh_dir
    data = arrays("sft")
    stems = list(json.loads(Path("data/bricknet/part_names.json").read_text()))

    def groups(rows):
        return load_records([get_graph(data, row) for row in rows], rows, stems)[0]

    names = {f.name for f in ast.parse((ROOT / "library.lego").read_text()).body}
    rules = [
        r
        for r in propose(
            groups(
                json.loads(Path("results/cohort_gallery/cohorts.json").read_text())[
                    "large"
                ]["rows"]
            )
        )
        if r.name in names
    ]
    assert "".join(r.body for r in rules) == (ROOT / "library.lego").read_text()
    test = groups(json.loads((ROOT / "summary.json").read_text())["heldout_rows"])
    used = global_pack(rules, offers(rules, test))
    assert len(used) == 1506
    sheet = Image.new("RGB", (1380, 1044), "#f3f5f1")
    d = ImageDraw.Draw(sheet)

    def label(x, y, s, size=16, bold=False, color="#193340"):
        d.text((x, y), s, font=renderer.font(size, bold), fill=color, anchor="lt")

    label(18, 15, "Nine two-brick rules", 32, True)
    label(
        19,
        58,
        "A supplies studs (teal)   /   B receives them (orange)   /   Dots show contact centers; numbers are B's local port IDs.",
        18,
    )
    records = []
    common = {
        "3024",
        "3023b",
        "3022",
        "3021",
        "3020",
        "3034",
        "3710",
        "3001",
        "3002",
        "3003",
        "3004",
        "3005",
        "3068b",
        "3069b",
        "3070b",
        "3623",
        "3666",
        "3795",
    }
    for j, r in enumerate(sorted(rules, key=lambda r: r.name)[:9]):
        assert r.name == f"r{j:03}"
        options = [o for _, c, o in used if c.startswith(r.name + "(")]

        def rank(o):
            types = list(map(ast.literal_eval, o.values[:2]))
            return (
                j == 7 and o.values[5] == "7",
                j not in (1, 3, 6) and types[0] == types[1],
                -sum(t in common for t in types),
                o.row,
                o.nodes,
            )

        o = min(options, key=rank)
        raw = get_graph(data, o.row)
        graph = one_graph(raw)
        a, b = o.nodes
        ta, tb = [ast.literal_eval(v) for v in o.values[:2]]
        edges = [
            (int(pa), int(pb)) for i, pa, k, pb in raw["edge_idx"] if {i, k} == {a, b}
        ]
        selected = [raw["edge_idx"][s - len(raw["part_ids"])] for s in o.slots[2:]]
        ports = [(int(pa), int(pb)) for i, pa, k, pb in selected]
        assert sorted(edges) == sorted(ports) and all(
            i == a and k == b for i, pa, k, pb in selected
        )
        poses = np.asarray(decode_graph(graph))
        poses = np.linalg.inv(poses[a]) @ poses
        pic = renderer.render(
            graph, (a, b), {a: TEAL, b: ORANGE}, 185, True, transforms=poses
        )
        # (N,3) float64: physical contact centers in A's local LDraw coordinate frame.
        points = np.array(
            [_part_info(graph.part_ids[a]).frames[pa][:3, 3] for pa, pb in ports]
        )
        points -= points.mean(axis=0)
        _, _, axes = np.linalg.svd(points, full_matrices=True)
        xy = points @ axes[:2].T
        for k in range(2):
            if axes[k, np.argmax(abs(axes[k]))] < 0:
                xy[:, k] *= -1
        xy *= min(131 / max(np.ptp(xy[:, 0]), 1), 106 / max(np.ptp(xy[:, 1]), 1))
        xy -= (xy.max(0) + xy.min(0)) / 2
        x = 12 + (j % 3) * 456
        y = 95 + (j // 3) * 314
        d.rounded_rectangle(
            (x, y, x + 447, y + 305), radius=10, fill="#fafafa", outline="#cdd6d1"
        )
        label(x + 12, y + 10, r.name, 22, True)
        label(
            x + 92,
            y + 14,
            f"{len(ports)} contact" + ("s" if len(ports) > 1 else ""),
            17,
        )
        sheet.paste(pic, (x + 16, y + 49))
        label(x + 247, y + 57, "B port map", 14, True)
        for (u, v), (pa, pb) in zip(xy, ports):
            cx = x + 307 + u
            cy = y + 144 + v
            d.ellipse(
                (cx - 10, cy - 10, cx + 10, cy + 10),
                fill="#f8dfc4",
                outline=ORANGE,
                width=2,
            )
            d.text(
                (cx, cy),
                str(pb),
                font=renderer.font(11, True),
                fill="#493320",
                anchor="mm",
            )
        label(x + 13, y + 246, f"A  {ta}", 16, True, "#176f66")
        label(x + 139, y + 246, f"B  {tb}", 16, True, "#995219")
        label(x + 13, y + 276, f"SFT {o.row}   |   p{a} → p{b}", 15)
        records.append(
            dict(
                rule=r.name,
                row=o.row,
                nodes=[a, b],
                types=[ta, tb],
                ports=ports,
                yaw=o.values[6],
                heldout_calls=len(options),
            )
        )
    sheet.save("docs/two_brick_rule_examples.png")
    (ROOT / "two_brick_examples.json").write_text(json.dumps(records, indent=2) + "\n")
    print(records)


if __name__ == "__main__":
    main()
