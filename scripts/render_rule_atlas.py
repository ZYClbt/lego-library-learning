"""Render the frozen BrickNet graph rules and audit their selected train/test calls."""
import ast
import json
import math
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from induce_graph_rules import load_records, propose, offers, global_pack
from method_matrix import datasets

DEST = Path("docs")
SHAPES = ["双砖", "三砖开放链", "四砖链", "四砖星形", "四砖环"]
COLORS = ["#c7e7e0", "#f7d99e", "#ccd8f1", "#f2cdd7"]
LETTERS = "ABCD"


def diagram(types, edges):
    n = len(types)
    neighbors = [set() for _ in types]
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    deg = list(map(len, neighbors))
    if max(deg) == 3:
        center = deg.index(3)
        order = [center, *sorted(neighbors[center])]
        coords = [(110, 55), (35, 55), (180, 23), (180, 87)]
        shape = SHAPES[3]
    else:
        start = next((i for i, d in enumerate(deg) if d == 1), 0)
        order = [start]
        while len(order) < n:
            order.append(min(neighbors[order[-1]] - set(order)))
        if n == 4 and min(deg) == 2:
            coords = [(55, 22), (165, 22), (165, 86), (55, 86)]
            shape = SHAPES[4]
        else:
            coords = [(27 + i * 166 / (n - 1), 53) for i in range(n)]
            shape = SHAPES[n - 2]
    pos = dict(zip(order, coords))
    bits = []
    for (a, b), count in Counter(edges).items():
        x, y = pos[a]
        X, Y = pos[b]
        length = math.hypot(X - x, Y - y)
        dx, dy = (X - x) / length, (Y - y) / length
        shift = 4 if (b, a) in edges else 0
        x, y = x - shift * dy, y + shift * dx
        X, Y = X - shift * dy, Y + shift * dx
        tipx, tipy = X - 17 * dx, Y - 17 * dy
        bx, by = tipx - 7 * dx, tipy - 7 * dy
        bits.append(
            f'<path d="M{x+17*dx:.1f},{y+17*dy:.1f} L{bx:.1f},{by:.1f}" stroke="#385261" stroke-width="2"/><polygon points="{tipx},{tipy} {bx-3*dy},{by+3*dx} {bx+3*dy},{by-3*dx}" fill="#385261"/>'
        )
        if count > 1:
            # Keep the upright count away from the shaft even when its direction reverses.
            mx, my = (x + X) / 2, (y + Y) / 2
            mx += 11 if abs(dy) > 0.8 else 0
            my -= 9 if abs(dy) <= 0.8 else 0
            bits.append(
                f'<text x="{mx}" y="{my}" fill="#304a59" font-size="11">×{count}</text>'
            )
    labels = list(dict.fromkeys(types))
    for i, t in enumerate(types):
        x, y = pos[i]
        bits.append(
            f'<circle cx="{x}" cy="{y}" r="14" fill="{COLORS[labels.index(t)]}" stroke="#597078"/><text x="{x}" y="{y+4.5}" font-size="13" font-weight="bold">{LETTERS[i]}</text>'
        )
    return (
        shape,
        '<g text-anchor="middle" fill="#213945" font-family="Arial, sans-serif">'
        + "".join(bits)
        + "</g>",
    )


def main():
    root = Path("results/induced_graph_rules")
    src = (root / "library.lego").read_text()
    names = {f.name for f in ast.parse(src).body}
    summary = json.loads((root / "summary.json").read_text())
    rows = [
        json.loads(Path("results/cohort_gallery/cohorts.json").read_text())["large"][
            "rows"
        ],
        summary["heldout_rows"],
    ]
    stems = list(json.loads(Path("data/bricknet/part_names.json").read_text()))
    batches = []
    for i, graphs in enumerate(datasets("large")):
        groups, _ = load_records(graphs, rows[i], stems)
        if i == 0:
            rules = [r for r in propose(groups) if r.name in names]
            assert "".join(r.body for r in rules) == src
        by_rule = defaultdict(list)
        for _, call, o in global_pack(rules, offers(rules, groups)):
            by_rule[call.split("(")[0]].append(o)
        assert sum(map(len, by_rule.values())) == (1481, 1506)[i]
        batches.append(by_rule)
    cards = defaultdict(list)
    mini = defaultdict(list)
    for r in rules:
        n, edges = r.topology
        types = [
            f"T{x}" if isinstance(x, int) else ast.literal_eval(x) for x in r.exprs[:n]
        ]
        shape, drawing = diagram(types, edges)
        bindings = " · ".join(f"{LETTERS[i]}={t}" for i, t in enumerate(types))
        train, test = (b[r.name] for b in batches)
        assert train
        ids = sorted({x.row for x in test})
        ex = (test or train)[0]
        example = "，".join(
            f"{LETTERS[i]}={ast.literal_eval(v)}" for i, v in enumerate(ex.values[:n])
        )
        tag = " <small>成对安装</small>" if r.name in summary["paired"] else ""
        details = f'<p>实例取自{"留出" if test else "训练"}模型 SFT {ex.row}：{example}。</p><p>调用过此规则的留出行号：{", ".join(map(str,ids)) or "无"}。</p><pre>{escape(r.body.rstrip())}</pre>'
        cards[shape].append(
            f'<article id="{r.name}" data-shape="{shape}" data-hit="{int(bool(test))}"><h3>{r.name}{tag}</h3><svg viewBox="0 0 220 108" role="img" aria-label="{r.name} {shape}">{drawing}</svg><p class="types">{bindings}</p><p>训练 {len(train)} 次 · 留出 {len(test)} 次／{len(ids)} 个模型</p><details><summary>实例、留出行号与完整定义</summary>{details}</details></article>'
        )
        mini[shape].append((r.name, drawing))
    assert len(names) == sum(map(len, cards.values())) == 75
    page = """<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>75 条 LEGO 图规则</title><style>
    *{box-sizing:border-box}body{font:16px/1.6 system-ui,sans-serif;color:#203640;background:#fafaf6;max-width:1400px;margin:30px auto;padding:0 3vw}h1{font-size:clamp(26px,4vw,44px);margin-bottom:0}h2{margin:32px 0 10px;border-bottom:2px solid #a9bbb5}h3{margin:0;font:700 18px ui-monospace,monospace}small{color:#236250;font:13px system-ui}p{margin:8px 0}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(275px,1fr));gap:12px;align-items:start}article{background:white;border:1px solid #c5d1cf;padding:15px;border-radius:8px}svg{display:block;width:100%;height:116px}.types{font:14px ui-monospace,monospace}article p,details{font-size:14px}summary{color:#24675a;cursor:pointer}pre{overflow:auto;background:#f2f5f2;padding:8px;font-size:12px}select,input{font:inherit;border:1px solid #98aba4;padding:4px;border-radius:4px}nav{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}article[hidden],section[hidden]{display:none}
    </style><h1>75 条 LEGO 局部图规则</h1><p>每个圆是一块砖。A–D 标识砖的位置；同一张图里同色表示型号必须相同，不同变量也可以取相同型号。T 是可变型号，数字或零件编号是固定型号。颜色不表示砖的实际颜色。</p><p>箭头从凸点端指向配合端；×2 表示这一对砖有两处接触，无标注表示一次。展开卡片可核对具体端口、颜色、角度的常量与相等约束。训练和留出各 80 个模型；次数为整库竞争后实际采用的调用。</p><nav><label>形状 <select id="shape"><option value="">全部</option>"""
    page += (
        "".join(f"<option>{s}</option>" for s in SHAPES)
        + '</select></label><label>规则 <input id="query" placeholder="如 r038" size="8"></label><label><input type="checkbox" id="hit"> 仅看留出中使用的规则</label><output id="count"></output></nav>'
    )
    for s in SHAPES:
        page += (
            f'<section><h2>{s} · {len(cards[s])} 条</h2><div class="grid">'
            + "".join(cards[s])
            + "</div></section>"
        )
    page += """<script>function filter(){let n=0;for(const a of document.querySelectorAll("article")){a.hidden=!!((shape.value&&shape.value!==a.dataset.shape)||(hit.checked&&a.dataset.hit==="0")||!a.id.includes(query.value.trim().toLowerCase()));if(!a.hidden)n++}for(const s of document.querySelectorAll("section"))s.hidden=!s.querySelector("article:not([hidden])");count.textContent=n+" / 75 条"}document.querySelector("nav").oninput=filter;filter()</script></html>"""
    (DEST / "graph_rule_atlas.html").write_text(page)
    # Compact all-rule map for inline viewing. Labels are expanded in the HTML cards.
    import cairosvg

    sections = []
    y = 65
    for s, en in zip(
        SHAPES,
        [
            "Two bricks",
            "Three-brick path",
            "Four-brick path",
            "Four-brick star",
            "Four-brick cycle",
        ],
    ):
        sections.append(
            f'<text x="24" y="{y}" font-size="20" font-weight="bold">{en} · {len(mini[s])}</text>'
        )
        y += 12
        for i, (name, drawing) in enumerate(mini[s]):
            x = 18 + (i % 6) * 175
            top = y + (i // 6) * 100
            sections.append(
                f'<rect x="{x}" y="{top}" width="168" height="95" rx="5" fill="white" stroke="#cedbd6"/><text x="{x+8}" y="{top+17}" font-size="14" font-weight="bold">{name}</text><g transform="translate({x+4},{top+17}) scale(.72)">{drawing}</g>'
            )
        y += 100 * math.ceil(len(mini[s]) / 6) + 28
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1068" height="{y}" font-family="Arial" fill="#203944"><rect width="100%" height="100%" fill="#fafaf6"/><text x="24" y="30" font-size="24" font-weight="bold">75 learned LEGO rules</text>'
        + "".join(sections)
        + "</svg>"
    )
    cairosvg.svg2png(
        bytestring=svg.encode(), write_to=str(DEST / "graph_rule_atlas.png")
    )
    print({s: len(cards[s]) for s in SHAPES})


if __name__ == "__main__":
    main()
