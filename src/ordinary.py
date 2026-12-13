"""Short codes for frequent fields and order-preserving grouped contact records."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import struct

from src import wire as w

FIELDS = ("stem", "color", "yaw")
ZERO_ROT = bytes(24)


class BitCount(w.Writer):
    def __init__(self):
        self.size = 0

    def code(self, value, width):
        self.size += width
        return value


def field_key(field, value):
    return struct.pack(">d", value) if field == "yaw" else value


def from_key(field, key):
    return struct.unpack(">d", key)[0] if field == "yaw" else key


@dataclass
class Dictionary:
    entries: dict
    indices: dict

    @classmethod
    def build(cls, entries):
        return cls(entries, {field: {v: i for i, v in enumerate(values)} for field, values in entries.items()})

    def field(self, stream, field, value=0):
        if field not in self.entries or not self.entries[field]:
            return w.typed(stream, field, value)
        values = self.entries[field]
        width = w.width(len(values))
        key = field_key(field, value)
        index = self.indices[field].get(key)
        if stream.code(int(index is not None), 1):
            return from_key(field, values[stream.code(index or 0, width)])
        return w.typed(stream, field, value)


def dictionary_header(stream, dictionary=None):
    entries = {}
    for field in FIELDS:
        values = dictionary.entries[field] if dictionary else ()
        count = w.gamma(stream, len(values))
        entries[field] = tuple(field_key(field, w.typed(stream, field, from_key(field, values[i]) if values else 0))
                               for i in range(count))
    return Dictionary.build(entries)


def fit_dictionary(training_graphs) -> Dictionary:
    counts = {field: Counter() for field in FIELDS}
    for nodes, edges in training_graphs:
        counts["stem"].update(k for k, _ in nodes)
        counts["color"].update(c for _, c in nodes)
        counts["yaw"].update(field_key("yaw", edge[5]) for edge in edges)
    entries = {}
    for field, freq in counts.items():
        lengths = {}
        for value in freq:
            counter = BitCount()
            w.typed(counter, field, from_key(field, value))
            lengths[value] = counter.size
        best_gain, best = 0, ()
        for width in range(w.width(len(freq))+1):
            # At fixed index width, each entry saves an independent number of bits.
            ranking = sorted(((n*(lengths[v]-width)-lengths[v], v) for v, n in freq.items()),
                             key=lambda item: (-item[0], item[1]))
            gain = -sum(freq.values())  # one reference/literal flag per observation
            for count, (increment, _) in enumerate(ranking[:1 << width], 1):
                if increment <= 0:
                    break
                gain += increment
                net = gain - w.bits(count) + w.bits(0)
                if w.width(count) == width and net > best_gain:
                    best_gain, best = net, tuple(v for _, v in ranking[:count])
        entries[field] = best
    return Dictionary.build(entries)


def contact_payload(stream, dictionary, a, b, edge=None):
    _, p, _, q, kind, yaw, flip, rot = edge or (0, 0, 0, 0, 0, 0., False, (0.,)*3)
    p = w.gamma(stream, p)
    q = w.gamma(stream, q)
    kind = stream.code(kind, 3)
    yaw = dictionary.field(stream, "yaw", yaw)
    flip = bool(stream.code(int(flip), 1))
    rot = tuple(w.real(stream, v) for v in rot) if stream.code(int(struct.pack(">ddd", *rot) != ZERO_ROT), 1) else (0.,)*3
    return a, p, b, q, kind, yaw, flip, rot


def grouped_contacts(stream, dictionary, node_count, residual_count, edges, *, payload=contact_payload):
    """The first free slot anchors a pair. Later slots are implicit runs or gamma-coded gaps."""
    writing = isinstance(stream, w.Writer)
    groups = defaultdict(list)
    for i, edge in enumerate(edges):
        a, b = edge[0], edge[2]
        groups[min(a, b), max(a, b)].append(i)
    restored = [None] * residual_count
    for first in range(residual_count):
        if restored[first] is not None:
            continue
        a, b = (edges[first][0], edges[first][2]) if writing else (0, 0)
        a = stream.code(a, w.width(node_count))
        b = stream.code(b, w.width(node_count))
        slots = groups[min(a,b), max(a,b)] if writing else ()
        count = 1 + w.gamma(stream, len(slots)-1 if writing else 0)
        consecutive = count == 1 or stream.code(int(writing and slots[-1] == first+count-1), 1)
        mixed = count > 1 and stream.code(int(writing and any(edges[i][0] != a for i in slots)), 1)
        slot = first
        for j in range(count):
            if j:
                step = 1 if consecutive else 1 + w.gamma(stream, slots[j]-slot-1 if writing else 0)
                slot += step
            edge = edges[slot] if writing else None
            reverse = mixed and j and stream.code(int(writing and edge[0] != a), 1)
            assert restored[slot] is None
            restored[slot] = payload(stream, dictionary, b if reverse else a, a if reverse else b, edge)
    return restored
