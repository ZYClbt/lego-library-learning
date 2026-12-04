"""Compare two SFT cohorts using deterministic, rooted local graph expansions."""
import json
import os
from collections import Counter, defaultdict, deque

import numpy as np

from component_subset import DATA, OUT, SEED, arrays, get_graph, triples
from larger_components import adjacency, canonical

DEST = "results/cohort_gallery"


def select_large(archive, targets):
    sizes = np.diff(archive["node_ptr"])
    edges = np.diff(archive["edge_ptr"])
    studs = np.diff(np.r_[0, np.cumsum(archive["edge_kind"] <= 1)][archive["edge_ptr"]])
    pool = np.flatnonzero(
        (sizes >= 60) & (sizes <= 120) & (edges > 0) & (5 * studs >= 4 * edges)
    )
    order = np.random.default_rng(SEED).permutation(pool).tolist()
    signatures = [json.dumps(target["signature"]) for target in targets]
    centers = {t["signature"][0] for t in targets}
    groups = defaultdict(list)
    inventories = {}
    for row in order:
        graph = get_graph(archive, row)
        inventories[row] = tuple(sorted(graph["part_ids"].tolist()))
        for key in triples(graph):
            if key[0] in centers and (encoded := json.dumps(key)) in signatures:
                groups[encoded].append(row)
    rows, used = [], set()
    for key in [*signatures, None]:
        added = 0
        for row in order if key is None else groups[key]:
            if inventories[row] in used:
                continue
            used.add(inventories[row])
            rows.append(row)
            added += 1
            if len(rows) == 80:
                return sorted(rows), len(pool)
            if key is not None and added == 8:
                break
    raise ValueError("Insufficient unique inventories")


def find_witness(key, labels, adj):
    """Match all internal edges, port labels and nonedges of a connected signature."""
    types, edges = key
    pattern = [dict() for _ in types]
    for a, b, ports in edges:
        pattern[a][b] = ports
        pattern[b][a] = tuple(sorted((1 - d, q, p, yaw) for d, p, q, yaw in ports))
    counts = Counter(labels)
    order = [min(range(len(types)), key=lambda i: counts[types[i]])]
    while len(order) < len(types):
        order.append(
            max(
                (i for i in range(len(types)) if i not in order),
                key=lambda i: (sum(j in pattern[i] for j in order), -counts[types[i]]),
            )
        )

    def extend(mapping):
        if len(mapping) == len(order):
            return sorted(mapping.values())
        i = order[len(mapping)]
        parent = next((j for j in mapping if j in pattern[i]), None)
        candidates = range(len(labels)) if parent is None else adj[mapping[parent]]
        for n in candidates:
            if n in mapping.values() or labels[n] != types[i]:
                continue
            if all(adj[n].get(m) == pattern[i].get(j) for j, m in mapping.items()):
                found = extend({**mapping, i: n})
                if found is not None:
                    return found
        return None

    return extend({})


def discover(archive, rows, stems, on_candidates=None):
    groups = defaultdict(dict)
    for row in rows:
        labels, adj = adjacency(get_graph(archive, row))
        seen = set()
        for root in range(len(labels)):
            for reverse in (False, True):
                queue, queued, nodes = deque([root]), {root}, []
                while queue and len(nodes) < 16:
                    node = queue.popleft()
                    if any(() in adj[node].get(i, ()) for i in nodes):
                        continue
                    nodes.append(node)
                    subset = tuple(sorted(nodes))
                    if len(nodes) >= 3 and subset not in seen:
                        seen.add(subset)
                        if len({labels[i] for i in nodes}) > 1:
                            key = canonical(nodes, labels, adj)
                            groups[key].setdefault(row, subset)
                    neighbors = sorted(
                        adj[node],
                        key=lambda i: (adj[node][i], labels[i], i),
                        reverse=reverse,
                    )
                    for other in neighbors:
                        if other not in queued and () not in adj[node][other]:
                            queued.add(other)
                            queue.append(other)
    ranked = sorted(
        (k for k, v in groups.items() if len(v) >= 2),
        key=lambda k: (-len(k[0]), -len(groups[k]), -len(set(k[0])), k),
    )
    if on_candidates is not None:
        on_candidates({k: groups[k] for k in ranked})
    # Show distinct part inventories and reuse contexts, including one widely shared example.
    picks = []
    for order in [
        ranked,
        sorted(ranked, key=lambda k: (-len(groups[k]), -len(k[0]))),
        ranked,
    ]:
        for key in order:
            if all(
                set(key[0]) != set(prev[0]) and set(groups[key]) != set(groups[prev])
                for prev in picks
            ):
                picks.append(key)
                break
    for key in picks:
        original = set(groups[key])
        for row in rows:
            labels, adj = adjacency(get_graph(archive, row))
            match = find_witness(key, labels, adj)
            if match is not None:
                assert canonical(match, labels, adj) == key
                groups[key][row] = match
            else:
                assert row not in original
    return dict(
        rows=rows,
        sizes=[int(np.diff(archive["node_ptr"][i : i + 2])[0]) for i in rows],
        recurring_by_size=dict(sorted(Counter(len(k[0]) for k in ranked).items())),
        examples=[
            dict(
                parts=dict(Counter(stems[i] for i in k[0])),
                size=len(k[0]),
                contacts=sum(len(e) for _, _, e in k[1]),
                witnesses=groups[k],
            )
            for k in picks
        ],
    )


if __name__ == "__main__":
    os.makedirs(DEST, exist_ok=True)
    with open(os.path.join(OUT, "sft_rows.json")) as f:
        small = json.load(f)
    with open(os.path.join(OUT, "targets.json")) as f:
        targets = json.load(f)
    with open(os.path.join(DATA, "part_names.json")) as f:
        stems = list(json.load(f))
    archive = arrays("sft")
    large, pool = select_large(archive, targets)
    result = {"eligible_large": pool}
    for name, rows in (("small", small), ("large", large)):
        assert len(set(rows)) == 80
        result[name] = discover(archive, rows, stems)
        directory = os.path.join(DATA, "component_subset_" + name)
        os.makedirs(directory, exist_ok=True)
        subset = {
            k: np.r_[0, np.cumsum(np.diff(v)[rows])]
            if k.endswith("_ptr")
            else np.concatenate([get_graph(archive, r)[k] for r in rows])
            for k, v in archive.items()
        }
        np.savez_compressed(os.path.join(directory, "graphs.npz"), **subset)
        print(name, result[name]["recurring_by_size"], flush=True)
    with open(os.path.join(DEST, "cohorts.json"), "w") as f:
        json.dump(result, f, indent=2)
