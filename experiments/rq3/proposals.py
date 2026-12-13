"""Validate size-filtered nominations on training graphs before fitting."""
from collections import Counter, defaultdict

import numpy as np

from src.rules import MIN_BRICKS, MAX_BRICKS, extract

def legal(graph, members):
    links = {n:set() for n in members}
    for slot, (a, _, b, _) in enumerate(graph['edge_idx']):
        if a in links and b in links:
            if (a == b or graph['edge_kind'][slot] != 0 or graph['edge_flip'][slot]
                    or graph['edge_rot'][slot].any() or np.signbit(graph['edge_rot'][slot]).any()):
                return 'noncanonical_internal_contact'
            links[a].add(b)
            links[b].add(a)
    visited, pending = set(), [members[0]]
    while pending:
        node = pending.pop()
        if node not in visited:
            visited.add(node)
            pending.extend(links[node] - visited)
    return None if len(visited)==len(members) else 'disconnected'



def validate(instance: dict, rows: list, designs: dict):
    row = instance.get("design_id")
    ids = instance.get("bricks")
    if type(row) is not int or row not in rows:
        return "design_id"
    if not isinstance(ids, list) or not MIN_BRICKS <= len(ids) <= MAX_BRICKS or any(type(i) is not int for i in ids):
        return "brick_list"
    if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(designs[row]["part_ids"]):
        return "brick_ids"
    return legal(designs[row], ids)


def parse_panels(panels: list, designs: dict) -> tuple:
    stats = Counter()
    provenance = defaultdict(list)
    assert len(panels) == 20
    for start in (0, 10):
        assert sorted(row for p in panels[start:start+10] for row in p["rows"]) == sorted(designs)
    for panel in panels:
        assert len(panel["rows"]) == 8
        stats["excluded_by_size"] += panel.get("excluded_by_size", 0)
        for part in panel["components"]:
            assert part["label"].strip() and part["description"].strip()
            for instance in part["instances"]:
                error = validate(instance, panel["rows"], designs)
                if error == "brick_list":
                    stats["excluded_by_size"] += 1
                    continue
                stats["proposed"] += 1
                if error:
                    stats[error] += 1
                else:
                    stats["valid"] += 1
                    key = instance["design_id"], tuple(sorted(instance["bricks"]))
                    provenance[key].append((panel["key"], part["label"]))
    return provenance, dict(stats)


def entries(designs: dict, requested=None):
    from src.data import STEMS

    groups = defaultdict(lambda: defaultdict(list))
    for row, ids in requested or ():
        groups[row][len(ids)].append(ids)
    for row, graph in designs.items():
        selection = groups[row] if requested is not None else None
        for topo, _, ties, occ in extract(graph, row, STEMS, requested=selection):
            yield topo, ties, occ
