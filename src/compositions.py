"""Repeated units, contact layouts and lossless composition schedules."""
import struct
from collections import defaultdict
from dataclasses import dataclass
from src import wire as w
from src.local import length
from src.wire import primitive_edge


def leaf_ref(s, key=('p', 0)):
    (t, i) = key
    tag = s.code(('p', 'r', 'h').index(t), 2)
    return (('p', 'r', 'h')[tag], s.code(i, w.CATALOG_BITS if tag == 0 else 8))


@dataclass
class Unit:
    sym: tuple
    nodes: tuple
    children: tuple = ()
    seams: tuple = ()


class State:

    def __init__(self, data, batch):
        (ns, edges) = data
        self.N = len(ns)
        self.E = len(edges)
        self.edges = edges
        self.units = {}
        self.roots = 0
        covered = set()
        for (_, r, _, o) in batch:
            self.units[min(o.nodes)] = Unit(('r', r), o.nodes)
            covered.update(o.slots)
        for (i, (stem, _)) in enumerate(ns):
            if i not in covered:
                self.units[i] = Unit(('p', stem), (i,))
        self.available = {i for i in range(len(edges)) if i + self.N not in covered}
        self.edgecost = [length(primitive_edge, self.N, edge) for edge in edges]

    def proposals(self, definitions):
        owner = {node: (key, j) for (key, u) in self.units.items() for (j, node) in enumerate(u.nodes)}
        pairs = defaultdict(list)
        for slot in sorted(self.available):
            (node, pa, other, pb, kind, y, flip, rot) = self.edges[slot]
            (x, l) = owner[node]
            (z, r) = owner[other]
            if x == z:
                continue
            if x > z:
                (x, z) = (z, x)
                (l, r) = (r, l)
                (pa, pb) = (pb, pa)
                d = 1
            else:
                d = 0
            item = (d, l, pa, r, pb, struct.pack('>d', y))
            pairs[x, z].append((item, slot) if not (kind or flip or struct.pack('>ddd', *rot) != bytes(24)) else None)
        options = defaultdict(list)
        for ((x, z), es) in pairs.items():
            if None in es:
                continue
            a = self.units[x].sym
            b = self.units[z].sym
            if any((t == 'h' and definitions[i][0] for (t, i) in (a, b))):
                continue
            es.sort()
            back = sorted((((1 - d, r, pb, l, pa, y), slot) for ((d, l, pa, r, pb, y), slot) in es))
            if (b, a, back) < (a, b, es):
                (x, z) = (z, x)
                (a, b) = (b, a)
                es = back
            key = (0, a, b, tuple((field for (field, slot) in es)))
            options[key].append((x, z, tuple((slot for (field, slot) in es))))
        return options


def matches(edges, recur):
    if not recur:
        taken = set()
        for (x, y, slots) in sorted(edges):
            if x not in taken and y not in taken:
                taken.update((x, y))
                yield ((x, y), (slots,))
        return
    adj = defaultdict(list)
    incoming = set()
    for (x, y, s) in sorted(edges):
        adj[x].append((y, s))
        incoming.add(y)
    taken = set()
    for start in sorted(adj, key=lambda x: (x in incoming, x)):
        if start in taken:
            continue
        path = [start]
        seams = []
        seen = {start}
        while True:
            step = next(((y, s) for (y, s) in adj.get(path[-1], []) if y not in taken and y not in seen), None)
            if step is None:
                break
            (y, s) = step
            path.append(y)
            seen.add(y)
            seams.append(s)
        if seams:
            taken.update(path)
            yield (tuple(path), tuple(seams))


def leaf_credit(state, u):
    if u.sym[0] == 'h':
        return 8
    return 1 + (w.CATALOG_BITS if u.sym[0] == 'p' else 8) - w.width(state.N)


def marginal(state, path, seams, recur):
    gain = sum((leaf_credit(state, state.units[i]) for i in path)) - 8
    gain += sum((state.edgecost[s] - w.width(state.E) for link in seams for s in link))
    if recur:
        gain -= w.bits(len(path) - 1)
    return gain


def apply_hits(state, hits, idx):
    for (path, seams) in hits:
        children = tuple((state.units.pop(i) for i in path))
        nodes = tuple((n for u in children for n in u.nodes))
        state.units[min(nodes)] = Unit(('h', idx), nodes, children, seams)
        state.roots += 1 - sum((u.sym[0] == 'h' for u in children))
        for link in seams:
            state.available.difference_update(link)


def initial(data, byrow):
    return {row: State(d, byrow.get(row, [])) for (row, d) in data.items()}


def contact_layout(s, layout=()):
    read = isinstance(s, w.Reader)
    result = []
    for i in range(w.gamma(s, max(0, len(layout) - 1)) + 1):
        (d, l, pa, r, pb, yaw) = (0, 0, 0, 0, 0, bytes(8)) if read else layout[i]
        result.append((s.code(d, 1), w.gamma(s, l), w.gamma(s, pa), w.gamma(s, r), w.gamma(s, pb),
                       struct.pack('>d', w.real(s, struct.unpack('>d', yaw)[0]))))
    return tuple(result)


def shape(edges, left, right, slots):
    left_roles = {v: i for (i, v) in enumerate(left)}
    right_roles = {v: i for (i, v) in enumerate(right)}
    layout = []
    for ix in slots:
        (a, pa, b, pb, _, y, _, _) = edges[ix]
        if a in left_roles:
            v = (0, left_roles[a], pa, right_roles[b], pb, struct.pack('>d', y))
        else:
            v = (1, left_roles[b], pb, right_roles[a], pa, struct.pack('>d', y))
        layout.append(v)
    return tuple(layout)


def layout_arg(s, known, layout=()):
    if not known:
        new = True
    else:
        new = s.code(int(layout not in known), 1)
    if new:
        layout = contact_layout(s, layout)
        known.append(layout)
        return layout
    return known[s.code(known.index(layout) if isinstance(s, w.Writer) else 0, w.width(len(known)))]


def production(s, p=None):
    (mode, a, b, seam) = p or (0, ('p', 0), ('p', 0), ())
    mode = s.code(mode, 1)
    if s.code(int(a[0] == 'v'), 1):
        a = ('v', 0)
    else:
        a = leaf_ref(s, a)
    read = isinstance(s, w.Reader)
    if s.code(int(not seam), 1):
        return (mode, a, a, ())
    count = w.gamma(s, max(0, len(seam) - 1)) + 1
    result = []
    for j in range(count):
        (d, l, pa, r, pb, y) = (0, 0, 0, 0, 0, bytes(8)) if read else seam[j]
        d = s.code(d, 1)
        l = w.gamma(s, l)
        r = w.gamma(s, r)
        pa = -1 if s.code(int(pa == -1), 1) else w.gamma(s, pa)
        pb = -1 if s.code(int(pb == -1), 1) else w.gamma(s, pb)
        y = b'' if s.code(int(not y), 1) else struct.pack('>d', w.real(s, struct.unpack('>d', y)[0]))
        result.append((d, l, pa, r, pb, y))
    return (mode, a, a, tuple(result))


def schedule(s, N, E, defs, roots, encoding_edges):
    """Read or write the composition anchors and the contact slots joining units."""
    anchors = {}
    joints = {}
    read = isinstance(s, w.Reader)
    num = w.gamma(s, len(roots))
    for j in range(num):
        tree = None if read else roots[j]
        idx = s.code(tree.sym[1] if tree else 0, 8)
        (rec, a, _, seam) = defs[idx]
        if a[0] == 'v':
            a = ('p', s.code(0 if read else tree.children[0].sym[1], w.CATALOG_BITS))
        k = 1 + w.gamma(s, 0 if read else len(tree.children) - 1) if rec else 2

        def child(index):
            anchor = s.code(0 if read else min(tree.children[index].nodes), w.width(N))
            assert anchor not in anchors
            anchors[anchor] = a
            return anchor
        known = []

        def extend(index):
            if index == 0:
                return child(0)
            previous_anchor = extend(index - 1)
            new_anchor = child(index)
            layout = seam
            if not layout:
                observed = () if read else shape(encoding_edges, tree.children[index - 1].nodes,
                                                tree.children[index].nodes, tree.seams[index - 1])
                layout = layout_arg(s, known, observed)
            for (z, (d, l, pa, r, pb, y)) in enumerate(layout):
                slot = s.code(0 if read else tree.seams[index - 1][z], w.width(E))
                original = None if read else encoding_edges[slot]
                if pa < 0:
                    pa = w.gamma(s, 0 if read else original[3 if d else 1])
                if pb < 0:
                    pb = w.gamma(s, 0 if read else original[1 if d else 3])
                yaw = struct.unpack('>d', y)[0] if y else w.real(s, 0 if read else original[5])
                endpoints = ((previous_anchor, l), pa, (new_anchor, r), pb)
                if d:
                    endpoints = (endpoints[2], pb, endpoints[0], pa)
                assert slot not in joints
                joints[slot] = (*endpoints, yaw)
            return new_anchor
        extend(k - 1)
    return (anchors, joints)


def fixed_layout_gain(st, path, slots, key):
    (rec, a, _, fields) = key
    total = marginal(st, path, slots, rec) - (w.CATALOG_BITS if a[0] == 'v' else 0)
    for seam in slots:
        for (z, i) in enumerate(seam):
            (d, _, pa, _, pb, y) = fields[z]
            edge = st.edges[i]
            if pa < 0:
                total -= w.bits(edge[3 if d else 1])
            if pb < 0:
                total -= w.bits(edge[1 if d else 3])
            if not y:
                total -= 2 if edge[5] == 0 else 65
    return total


def gain(st, path, slots, key):
    """Charge each distinct contact layout once per composition call."""
    if key[3]:
        return fixed_layout_gain(st, path, slots, key)
    cost = w.Writer()
    known = []
    for (left, right, indices) in zip(path, path[1:], slots):
        layout_arg(cost, known, shape(st.edges, st.units[left].nodes, st.units[right].nodes, indices))
    return marginal(st, path, slots, key[0]) - (w.CATALOG_BITS if key[1][0] == 'v' else 0) - len(cost.data)


def candidates(st):
    result = defaultdict(list)
    for (key, edges) in st.proposals([]).items():
        (_, a, b, fields) = key
        if a != b or a[0] == 'h':
            continue
        signatures = [fields]
        signatures.append(tuple(((d, l, -1, r, -1, y) for (d, l, pa, r, pb, y) in fields)))
        signatures.append(())
        for seam in signatures:
            for sym in (a, ('v', 0)) if a[0] == 'p' else (a,):
                result[sym, seam].extend(edges)
    return result


def options(states):
    return {row: candidates(st) for (row, st) in states.items()}


def available_hits(states, opts, key):
    (rec, a, _, seam) = key
    hits = {}
    for (row, all_edges) in opts.items():
        st = states[row]
        edges = [edge for edge in all_edges.get((a, seam), []) if all((i in st.units and st.units[i].sym[0] != 'h' for i in edge[:2]))]
        if edges:
            chosen = [(p, s) for (p, s) in matches(edges, rec) if gain(st, p, s, key) > 0]
            if chosen:
                hits[row] = chosen
    return hits


def learn(data, byrow, family, cap=32):
    st = initial(data, byrow)
    opts = options(st)
    keys = {(rec, a, a, seam) for d in opts.values() for (a, seam) in d for rec in family}
    defs = []
    gains = []
    for step in range(cap):
        best = 0
        winner = None
        for key in sorted(keys):
            across = available_hits(st, opts, key)
            if len(across) < 2:
                continue
            lens = {len(p) for hits in across.values() for (p, s) in hits}
            if key[0] and (len(lens) < 2 or max(lens) < 3):
                continue
            value = sum((gain(st[row], p, s, key) for (row, hits) in across.items() for (p, s) in hits))
            value -= length(production, key) + w.bits(step + 1) - (w.bits(step) if step else 0)
            if not step:
                value -= len(st)
            value -= sum((w.bits(st[row].roots + len(hits)) - w.bits(st[row].roots) for (row, hits) in across.items()))
            if value > best:
                best = value
                winner = key
                wh = across
        if not winner:
            break
        keys.remove(winner)
        defs.append(winner)
        gains.append(best)
        for (row, hits) in wh.items():
            apply_hits(st[row], hits, step)
    return (defs, st, gains)
