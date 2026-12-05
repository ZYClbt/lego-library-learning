"""Summarize the frozen rule library, underlying graph shapes and reference training signatures."""
import ast
import json
from collections import Counter, defaultdict

import numpy as np

from component_subset import DATA, get_graph
from induce_graph_rules import load_records, propose, offers, global_pack
from large_structure_methods import ARCHIVE
import os


def main():
    with open(os.path.join(DATA, "part_names.json")) as f:
        stems = list(json.load(f))
    with open("results/cohort_gallery/cohorts.json") as f:
        rows = json.load(f)["large"]["rows"]
    with np.load(ARCHIVE) as z:
        archive = dict(z)
    groups, _ = load_records(
        [get_graph(archive, i) for i in range(len(rows))], rows, stems
    )
    with open("results/induced_graph_rules/library.lego") as f:
        lib = f.read()
    names = {fn.name for fn in ast.parse(lib).body}
    rules = [r for r in propose(groups) if r.name in names]
    assert len(rules) == 75 and "".join(r.body for r in rules) == lib
    batch = global_pack(rules, offers(rules, groups))
    calls = Counter(c.split("(")[0] for _, c, _ in batch)
    assert sum(calls.values()) == 1481
    shapes = Counter()
    topologies = set()
    names_by_deg = {
        (1, 1): "双砖",
        (1, 1, 2): "三砖开放链",
        (2, 2, 2): "三角形",
        (1, 1, 2, 2): "四砖链",
        (1, 1, 1, 3): "四砖星形",
        (2, 2, 2, 2): "四砖环",
        (1, 2, 2, 3): "三角形带尾",
        (2, 2, 3, 3): "四砖五边",
        (3, 3, 3, 3): "四砖完全图",
    }
    lines = []
    for r in rules:
        n, edges = r.topology
        topologies.add(r.topology)
        support = defaultdict(set)
        for fixed, _, o in groups[r.topology]:
            if r.offer(o):
                support[fixed].add(o.row)
        nfixed = sum(len(v) >= 2 for v in support.values())
        pairs = {tuple(sorted(e)) for e in edges}
        shape = names_by_deg[
            tuple(sorted(sum(i in edge for edge in pairs) for i in range(n)))
        ]
        shapes[shape] += 1
        roles = "ABCD"
        types = "，".join(
            f'{roles[i]}={("T"+str(x)) if isinstance(x,int) else x}'
            for i, x in enumerate(r.exprs[:n])
        )
        contacts = "，".join(
            f"{roles[a]}→{roles[b]}" + (f"×{v}" if v > 1 else "")
            for (a, b), v in sorted(Counter(edges).items())
        )
        lines.append(
            f"| {r.name} | {shape} | {types} | {contacts} | {nfixed} | {calls[r.name]} |"
        )
    with open("docs/graph_rule_catalogue_zh.md", "w") as f:
        f.write(
            "# 75 条冻结规则逐条对照\n\nA–D 是砖的位置，同一个 T 表示型号必须相同，不同变量允许取相同值。箭头从凸点端指向配合端，× 表示两个零件之间的接触数。表中省略颜色、角度和端口的常量或等式，完整约束见[可执行定义](../results/induced_graph_rules/library.lego)。固定组件数按训练模型行去重后要求至少两行匹配；调用数则来自整库竞争后的训练改写。\n\n"
        )
        f.write(
            "按无方向且合并多重边的拓扑统计："
            + "、".join(f"{k} {v} 条" for k, v in shapes.items())
            + f"。保留方向和边数时共有 {len(topologies)} 类。\n\n"
        )
        f.write(
            "| 规则 | 形状 | 型号约束 | 接触方向与数量 | 匹配的复现固定组件数 | 实际调用数 |\n|---|---|---|---|---:|---:|\n"
            + "\n".join(lines)
            + "\n"
        )
    print(shapes, len(topologies))


if __name__ == "__main__":
    main()
