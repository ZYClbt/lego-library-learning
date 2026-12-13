"""Local construction costs, spatial patterns and joint MDL selection."""
import ast
import itertools
import os
import subprocess
from collections import defaultdict
from functools import lru_cache
import numpy as np
from src import wire as w, spatial
from src.data import STEMS as stems, SPLIT
from src.rules import load_records, initial_proposals
from src.wire import primitive_edge
vocab = {stem: i for (i, stem) in enumerate(stems)}
base = []
defs = []
pool = []


def nested(x):
    return tuple(map(nested, x)) if isinstance(x, list) else x


def rounded(v):
    return tuple((int(round(x)) if abs(x - round(x)) < 1e-07 else round(float(x), 7) for x in v))


def blocks(rule, o):
    groups = defaultdict(list)
    for (j, edge) in enumerate(rule.topology[1]):
        for (end, node) in enumerate(edge):
            groups[2 * node + end].append((2 * len(o.nodes) + 3 * j + end, edge[1 - end]))
    for (k, items) in groups.items():
        variables = {rule.exprs[c] for (c, _) in items if isinstance(rule.exprs[c], int)}
        if len(variables) < 2:
            continue
        yield (k, ast.literal_eval(o.values[k // 2]), tuple(int(o.values[c]) for c, _ in items),
               tuple(peer for _, peer in items), variables)


@lru_cache(None)
def projected(stem, end, ids):
    """Enumerate affine port layouts relative to the bounding box of each face."""
    grid = spatial.grid(stem, end)
    if any((i not in grid for i in ids)):
        return ()
    # (P, 3) float64 - connector centers in local coordinates.
    coords = np.array([grid[i] for i in ids])
    # (N, 3) float64 - all connector centers on this face.
    xyz = np.array(list(grid.values()))
    half = np.ptp(xyz, axis=0) / 2
    centered = coords - (xyz.min(0) + half)
    choices = []
    for (axis, w) in enumerate(half):
        z = centered[:, axis]
        zero = np.zeros(len(z), dtype=int)
        modes = {tuple(zero)}
        if w:
            modes.update([tuple(zero - 1), tuple(zero + 1), tuple(np.sign(z).astype(int)), tuple(np.clip(np.rint(z / w), -1, 1).astype(int))])
        choices.append(sorted(modes))
    result = []
    for axes in itertools.product(*choices):
        if not any((len(set(col)) > 1 for col in axes)):
            continue
        # (P, 3) integer - coefficients for the three brick half-extents.
        slopes = np.array(axes).T
        key = (tuple(map(rounded, slopes)), (0, 0, 0), tuple(map(rounded, centered - half * slopes)))
        result.append(key)
    return tuple(result)


def fields(r):
    (n, edges) = r.topology
    types = w.field_types(n, len(edges))
    defs = []
    for (t, x) in zip(types, r.exprs):
        if isinstance(x, int):
            defs.append((True, r.cols.index(x)))
        else:
            val = ast.literal_eval(x)
            defs.append((False, vocab[val] if t == 'stem' else val))
    return (n, edges, defs)


def length(fn, *args):
    s = w.Writer()
    fn(s, *args)
    return len(s.data)


def eligible(rule):
    (n, edges, fs) = rule
    groups = defaultdict(list)
    for (j, edge) in enumerate(edges):
        for (end, node) in enumerate(edge):
            groups[2 * node + end].append(2 * n + 3 * j + end)
    return {k: v for (k, v) in groups.items() if len({fs[c][1] for c in v if fs[c][0]}) >= 2}


def library(s, rs, hs):
    nd = w.gamma(s, len(rs))
    nh = w.gamma(s, len(hs))
    out_r = {}
    out_h = {}
    for i in range(nd):
        key = s.code(sorted(rs)[i] if rs else 0, 8)
        out_r[key] = w.construct(s, rs.get(key))
    for i in range(nh):
        key = s.code(sorted(hs)[i] if hs else 0, 5)
        out_h[key] = w.pattern(s, hs.get(key))
    return (out_r, out_h)


def bitvalues(r, o):
    (n, top) = base[r].topology
    types = w.field_types(n, len(top))
    costs = {}
    for col in base[r].cols:
        if types[col] == 'stem':
            costs[col] = w.CATALOG_BITS
        elif types[col] == 'yaw':
            costs[col] = 2 if float(o.values[col]) == 0 else 65
        else:
            costs[col] = w.bits(int(o.values[col]))
    return costs


def matches_for(rule, o):
    return all((o.values[i] == (o.values[x] if isinstance(x, int) else x) for (i, x) in enumerate(rule.exprs)))


def matching(groups):
    return [[o for (_, _, o) in groups.get(r.topology, ()) if matches_for(r, o)] for r in base]


def discover(options):
    candidates = defaultdict(dict)
    rows_seen = defaultdict(set)
    for (r, occ) in enumerate(options):
        for o in occ:
            for (k, stem, ids, peers, cols) in blocks(base[r], o):
                savings = sum((w.bits(int(o.values[c])) for c in cols)) - 7
                if savings <= 0:
                    continue
                for key in projected(stem, k % 2, ids):
                    h = (o.row, o.nodes[k // 2], k % 2, ids)
                    candidates[key][h] = savings
                    rows_seen[key].add(o.row)
    scores = []
    for (p, h) in candidates.items():
        if len(rows_seen[p]) >= 2:
            scores.append((sum(h.values()) - 5 - length(w.pattern, p), p))
    return sorted(scores, reverse=True)


@lru_cache(None)
def helpers(stem, end, ids):
    matched = []
    for (i, p) in enumerate(pool):
        if len(ids) != len(p[2]):
            continue
        try:
            res = spatial.ports(stem, end, p)
        except ValueError:
            continue
        if res == ids:
            matched.append(i)
    return matched


def records(options, data):
    rec = []
    raw = {}
    for (row, (ns, es)) in data.items():
        raw[row] = [1 + w.CATALOG_BITS + w.bits(c) for (_, c) in ns] + [length(primitive_edge, len(ns), v) for v in es]
    for (r, occ) in enumerate(options):
        rule = base[r]
        group = eligible(defs[r])
        for o in occ:
            n = len(o.nodes)
            N = len(data[o.row][0])
            E = len(data[o.row][1])
            costs = bitvalues(r, o)
            position_bits = w.width(n) + (n - 1) * w.width(N) + (len(o.slots) - n) * w.width(E)
            call_bits = 1 + 8 + position_bits + 1 + sum(costs.values())
            gain = sum(raw[o.row][s] for s in o.slots) - call_bits
            if gain > 0:
                rec.append((gain, r, (), o))
            bs = []
            for (k, stem, ids, peers, cols) in blocks(rule, o):
                for i in helpers(stem, k % 2, ids):
                    bs.append((k, i, cols))
            for combo in itertools.chain(((x,) for x in bs), itertools.combinations(bs, 2)):
                if len({k for (k, i, c) in combo}) != len(combo):
                    continue
                ch = tuple(sorted(((k, i) for (k, i, c) in combo)))
                saved = sum((costs[c] for c in set.union(*(c for (k, i, c) in combo)))) - 1 - len(combo) * (5 + w.width(len(group)))
                if saved > 0 and gain + saved > 0:
                    rec.append((gain + saved, r, ch, o))
    return sorted(rec, key=lambda x: (-x[0], x[1], x[2], x[3].row, x[3].slots))


def pack(rr, rs, hs):
    used = defaultdict(set)
    out = []
    for (g, r, ch, o) in rr:
        if r in rs and all((i in hs for (_, i) in ch)) and used[o.row].isdisjoint(o.nodes):
            out.append((g, r, ch, o))
            used[o.row].update(o.nodes)
    return out


def select(rr, initial):
    """Send a deterministic, gain-ranked offer stream to the C++ selector."""
    rid = {row: i for (i, row) in enumerate(SPLIT['train'])}
    vals = [f'{len(base)} {len(pool)} {len(rid)} {len(rr)} 0']
    vals += [f'{8 + length(w.construct, d)} {int(i in initial[0])}' for (i, d) in enumerate(defs)]
    vals += [f'{5 + length(w.pattern, p)} {int(i in initial[1])}' for (i, p) in enumerate(pool)]
    for (g, r, ch, o) in rr:
        mask = sum((1 << i for i in {i for (_, i) in ch}))
        vals.append(' '.join(map(str, (r, mask, g, rid[o.row], len(o.nodes), *o.nodes))))
    out = subprocess.run([os.environ['LEGO_SELECTOR']], input='\n'.join(vals), text=True, capture_output=True, check=True)
    (sc, *on) = map(int, out.stdout.split())
    rs = {i for i in on if i < len(base)}
    hs = {i - len(base) for i in on if i >= len(base)}
    return (sc, rs, hs)
