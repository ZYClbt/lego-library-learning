"""Render all models and three recovered components using the official BrickNet GLB meshes."""
import argparse
import json
import os
import struct
from functools import lru_cache

import numpy as np
from bricknet import decode_graph, load_catalog, load_graphs
from matplotlib import font_manager
from numba import njit
from PIL import Image, ImageDraw, ImageFont

from cohort_gallery import DATA, DEST

mesh_dir = None


@lru_cache(None)
def mesh(stem):
    b = open(os.path.join(mesh_dir, stem + ".glb"), "rb").read()
    n = struct.unpack_from("<I", b, 12)[0]
    j = json.loads(b[20 : 20 + n])
    offset = 28 + n

    def acc(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        w = 3 if a["type"] == "VEC3" else 1
        return np.frombuffer(
            b,
            {5126: "<f4", 5123: "<u2", 5125: "<u4", 5121: "u1"}[a["componentType"]],
            a["count"] * w,
            offset + v.get("byteOffset", 0) + a.get("byteOffset", 0),
        ).reshape(-1, w)

    return np.concatenate(
        [
            acc(p["attributes"]["POSITION"])[acc(p["indices"]).ravel().reshape(-1, 3)]
            for m in j["meshes"]
            for p in m["primitives"]
        ]
    )


@njit
def raster(tris, colors, ids, S):
    img = np.full((S, S, 3), 250, np.uint8)
    depth = np.full((S, S), -1e10)
    parts = np.full((S, S), -1)
    for t, P in enumerate(tris):
        a, b, c = P
        ax, ay, az = a
        bx, by, bz = b
        cx, cy, cz = c
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-8:
            continue
        for y in range(
            max(0, int(np.floor(min(ay, by, cy)))), min(S, int(max(ay, by, cy)) + 1)
        ):
            for x in range(
                max(0, int(np.floor(min(ax, bx, cx)))), min(S, int(max(ax, bx, cx)) + 1)
            ):
                u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / den
                v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / den
                w = 1 - u - v
                if min(u, v, w) < 0:
                    continue
                z = u * az + v * bz + w * cz
                if z > depth[y, x] + 1e-5:
                    depth[y, x] = z
                    img[y, x] = colors[t]
                    parts[y, x] = ids[t]
    return img, parts


COLORS = [(28, 144, 130), (212, 116, 46), (115, 91, 167)]
catalog = load_catalog().id_to_stem
angle = 0.63
elevation = 0.48
right = [np.cos(angle), 0, -np.sin(angle)]
forward = [
    np.sin(angle) * np.cos(elevation),
    -np.sin(elevation),
    np.cos(angle) * np.cos(elevation),
]
projection = np.stack([right, np.cross(forward, right), forward]).T


def render(
    graph, highlighted, color, size, isolated=False, *, transforms=None, view=projection
):
    mats = decode_graph(graph) if transforms is None else transforms
    triangles, colors, ids, selected = [], [], [], []
    offset = 0
    for component in graph.components:
        pieces = []
        for i in sorted(component):
            if isolated and i not in highlighted:
                continue
            m = mats[i]
            tri = (mesh(catalog[graph.part_ids[i]]) @ m[:3, :3].T + m[:3, 3]) @ view
            pieces.append((i, tri))
        if not pieces:
            continue
        left = min(t[:, :, 0].min() for _, t in pieces)
        for i, tri in pieces:
            tri[:, :, 0] += offset - left
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
            normal *= np.where(normal[:, 2:] < 0, -1, 1)
            shade = 0.56 + 0.44 * np.maximum(0, normal @ [-0.38, -0.72, 0.57])
            base = color if i in highlighted else (175, 186, 194)
            if isinstance(base, dict):
                base = base[i]
            triangles.append(tri)
            colors.append(shade[:, None] * base)
            ids.extend([i] * len(tri))
            selected.extend([i in highlighted] * len(tri))
        offset = max(t[:, :, 0].max() for _, t in pieces) + 20
    tri = np.concatenate(triangles)
    cols = np.concatenate(colors)
    ids = np.array(ids)
    mask = np.array(selected)
    lo = tri.min(axis=(0, 1))
    hi = tri.max(axis=(0, 1))
    S = 2 * size
    tri = (tri - (hi + lo) / 2) * ((S - 12) / max((hi - lo)[:2]))
    tri[:, :, :2] += S / 2
    image, labels = raster(tri, cols, ids, S)
    if mask.any():
        if not isolated:
            image = (image * 0.62 + 250 * 0.38).astype(np.uint8)
        overlay, labels = raster(tri[mask], cols[mask], ids[mask], S)
        image[labels >= 0] = overlay[labels >= 0]
    edge = ((labels != np.roll(labels, 1, 0)) | (labels != np.roll(labels, 1, 1))) & (
        labels >= 0
    )
    image[edge] = (image[edge] * 0.8).astype(np.uint8)
    return Image.fromarray(image).resize((size, size), Image.Resampling.LANCZOS)


def font(size, bold=False):
    prop = font_manager.FontProperties(
        family="DejaVu Sans", weight="bold" if bold else "normal"
    )
    return ImageFont.truetype(font_manager.findfont(prop), size)


def gallery(name, data):
    rows = data["rows"]
    examples = data["examples"]
    graphs = dict(
        zip(
            map(str, rows),
            load_graphs(os.path.join(DATA, "component_subset_" + name, "graphs.npz")),
        )
    )
    canvas = Image.new("RGB", (1640, 2015), "#fafafa")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, s, n=16, bold=False, color="#263746"):
        draw.text((x, y), s, font=font(n, bold), fill=color)

    label(
        22,
        12,
        ("Small" if name == "small" else "Larger") + " BrickNet models",
        42,
        True,
    )
    sizes = data["sizes"]
    label(
        23,
        69,
        f"80 SFT models   /   {min(sizes)}–{max(sizes)} bricks   /   median {np.median(sizes):g} bricks",
        24,
    )
    for j, ex in enumerate(examples):
        witnesses = ex["witnesses"]
        row = next(iter(witnesses))
        x = 24 + j * 537
        canvas.paste(
            render(graphs[row], witnesses[row], COLORS[j], 160, True), (x, 120)
        )
        label(
            x + 165,
            153,
            chr(65 + j) + "   " + str(ex["size"]) + " bricks",
            24,
            True,
            COLORS[j],
        )
        label(
            x + 165,
            191,
            f'{len(ex["parts"])} part types · {ex["contacts"]} contacts',
            17,
        )
        label(x + 165, 221, f"Found in {len(witnesses)} / 80 models", 16)
    label(
        23,
        294,
        "Model labels give SFT row and brick count. Letters mark detected examples; the first letter sets the highlight color.",
        21,
    )
    label(
        23,
        329,
        "Each model is scaled to fit. Gray shows context or models without a displayed example. Separate graph components are placed side by side.",
        17,
    )
    for index, r in enumerate(rows):
        row = str(r)
        hits = [j for j, ex in enumerate(examples) if row in ex["witnesses"]]
        x = 20 + 160 * (index % 10)
        y = 385 + 200 * (index // 10)
        nodes = examples[hits[0]]["witnesses"][row] if hits else []
        color = COLORS[hits[0]] if hits else (0, 0, 0)
        canvas.paste(render(graphs[row], nodes, color, 148), (x, y))
        label(x + 3, y + 151, "#" + row + " · " + str(sizes[index]) + " pcs", 15, True)
        if hits:
            label(
                x + 3, y + 172, " / ".join(chr(65 + j) for j in hits), 15, True, color
            )
    canvas.save(os.path.join(DEST, name + "_80.png"), optimize=True)
    print(name, "rendered", flush=True)


def nested_example():
    import tempfile
    from component_subset import arrays, get_graph
    from nested_components import OUT

    with open(os.path.join(OUT, "witnesses.json")) as src:
        report = json.load(src)
    rows = [21606, 3000]
    full = arrays("sft")
    raw = [get_graph(full, r) for r in rows]
    with tempfile.TemporaryFile() as subset:
        np.savez(
            subset,
            node_ptr=np.r_[0, np.cumsum([len(g["part_ids"]) for g in raw])],
            edge_ptr=np.r_[0, np.cumsum([len(g["edge_idx"]) for g in raw])],
            **{k: np.concatenate([g[k] for g in raw]) for k in raw[0]},
        )
        subset.seek(0)
        graphs = load_graphs(subset)
    canvas = Image.new("RGB", (1120, 330), "#fafafa")
    draw = ImageDraw.Draw(canvas)
    for i, (graph, split, row) in enumerate(
        zip(graphs, ["train", "additional_sft"], rows)
    ):
        nodes = report[split]["examples"]["h015"][str(row)]["nodes"]
        palette = {n: COLORS[j] for j, child in enumerate(nodes) for n in child}
        if i == 0:
            for j, child in enumerate(nodes):
                canvas.paste(
                    render(graph, child, COLORS[j], 260, True), (280 * j + 10, 38)
                )
                draw.text(
                    (280 * j + 10, 8),
                    ["g788  /  16 bricks", "g944  /  8 bricks"][j],
                    font=font(20, True),
                    fill=COLORS[j],
                )
        x = 570 + 280 * i
        canvas.paste(render(graph, palette, palette, 260, False), (x, 38))
        draw.text(
            (x, 8),
            ("Train" if i == 0 else "Additional SFT") + f"  /  #{row}",
            font=font(20, True),
            fill="#243644",
        )
    draw.text(
        (10, 303),
        "Teal and orange: the two nested calls. Gray: the rest of each build. Each view is scaled independently.",
        font=font(16),
        fill="#344955",
    )
    canvas.save(os.path.join(OUT, "h015.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mesh_dir", help="Directory containing the extracted BrickNet .glb files"
    )
    parser.add_argument(
        "--nested-example",
        action="store_true",
        help="Render the two frozen components of h015",
    )
    args = parser.parse_args()

    mesh_dir = args.mesh_dir
    if args.nested_example:
        nested_example()
    else:
        with open(os.path.join(DEST, "cohorts.json")) as src:
            result = json.load(src)
        for cohort in ("small", "large"):
            gallery(cohort, result[cohort])
