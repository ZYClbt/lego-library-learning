"""Binary DSL. Bits are concatenated; final file padding is excluded."""
import math
import struct


class Writer:

    def __init__(self):
        self.data = bytearray()

    def code(self, x, n):
        assert 0 <= x < 1 << n
        self.data.extend((x >> k & 1 for k in range(n - 1, -1, -1)))
        return x


class Reader:

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def code(self, x, n):
        assert self.pos + n <= len(self.data)
        value = 0
        for b in self.data[self.pos:self.pos + n]:
            value = 2 * value + b
        self.pos += n
        return value


def gamma(s, x=0):
    if isinstance(s, Writer):
        n = (x + 1).bit_length() - 1
        s.code(0, n)
        s.code(x + 1, n + 1)
        return x
    n = 0
    while s.code(0, 1) == 0:
        n += 1
    return (1 << n) + s.code(0, n) - 1


def width(n):
    return (n - 1).bit_length()


def bits(x):
    return 2 * (x + 1).bit_length() - 1


def real(s, x=0.0):
    if s.code(int(x != 0), 1):
        payload = s.code(int.from_bytes(struct.pack('>d', x), 'big'), 64)
        return struct.unpack('>d', payload.to_bytes(8, 'big'))[0]
    return math.copysign(0.0, -1 if s.code(int(math.copysign(1, x) < 0), 1) else 1)


def typed(s, t, x=0):
    if t == 'stem':
        return s.code(x, CATALOG_BITS)
    if t == 'yaw':
        return real(s, x)
    return gamma(s, x)


def scalar(s, x=0):
    if s.code(int(not float(x).is_integer()), 1):
        return real(s, x)
    v = gamma(s, 2 * abs(int(x)) - int(x < 0))
    return -(v + 1) // 2 if v % 2 else v // 2


def pattern(s, p=None):
    (slope, bias, offsets) = p or ((0, 0, 0), (0, 0, 0), ())
    elastic = s.code(int(isinstance(slope[0], tuple)), 1)
    n = 1 + gamma(s, max(0, len(offsets) - 1))
    read = isinstance(s, Reader)

    def vec(v):
        return tuple((scalar(s, x) for x in v))
    zero = (0, 0, 0)
    a = tuple((vec(zero if read else slope[i]) for i in range(n))) if elastic else vec(slope)
    b = vec(bias)
    off = tuple((vec(zero if read else offsets[i]) for i in range(n)))
    return (a, b, off)


def field_types(n, e):
    return ['stem'] * n + ['color'] * n + ['port', 'port', 'yaw'] * e


def construct(s, definition=None):
    (n, edges, fields) = definition or (2, [], [])
    n = gamma(s, n - 2) + 2
    e = gamma(s, max(0, len(edges) - 1)) + 1
    read = isinstance(s, Reader)
    topology = [tuple((s.code(0 if read else edges[i][j], width(n)) for j in (0, 1))) for i in range(e)]
    output = []
    for (j, t) in enumerate(field_types(n, e)):
        (var, val) = (False, 0) if read else fields[j]
        variable = s.code(int(var), 1)
        output.append((variable, gamma(s, val) if variable else typed(s, t, val)))
    return (n, topology, output)


def catalog_setup(n):
    global CATALOG_BITS
    CATALOG_BITS = width(n)


def primitive_edge(s, n, datum=None):
    (a, p, b, q, k, y, flip, rot) = datum or (0, 0, 0, 0, 0, 0.0, False, (0.0, 0.0, 0.0))
    a = s.code(a, width(n))
    p = gamma(s, p)
    b = s.code(b, width(n))
    q = gamma(s, q)
    k = s.code(k, 3)
    y = real(s, y)
    flip = s.code(int(flip), 1)
    rot = tuple((real(s, z) for z in rot)) if s.code(int(struct.pack('>ddd', *rot) != bytes(24)), 1) else (0.0, 0.0, 0.0)
    return (a, p, b, q, k, y, flip, rot)


def graph_fields(g):
    """Preserve node order, contact order and the original floating-point fields."""
    nodes = list(zip(map(int, g['part_ids']), map(int, g['colors'])))
    edges = [(*map(int, t), int(k), float(y), bool(f), tuple(map(float, rot)))
             for t, k, y, f, rot in zip(g['edge_idx'], g['edge_kind'], g['edge_yaw'],
                                       g['edge_flip'], g['edge_rot'], strict=True)]
    return (nodes, edges)


def exact(graph: tuple) -> tuple:
    (nodes, edges) = graph
    return (nodes, [(a, p, b, q, k, struct.pack('>dddd', y, *rot), flip) for (a, p, b, q, k, y, flip, rot) in edges])
