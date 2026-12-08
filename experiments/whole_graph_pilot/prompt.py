"""Render the first three complete training graphs in their saved order."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../server_baselines'))
from cohorts import graphs, split_rows
from streams import STEMS, w

INSTRUCTION = """Look at these three complete LEGO graphs. Propose up to three reusable
construction rules supported by specific brick IDs in at least two different graphs.
State which constraints are required, which can vary, and one near miss. Prefer
rules that explain multiple records. Do not assume a build order or infer spatial
positions from port numbers. Report no rule if the evidence is insufficient.
Brick IDs are zero-based positions in the brick list, given as part/color. Each
contact is sourceBrick.port>destinationBrick.port:attributeID. Contacts and bricks
retain input order. Each attribute tuple stores kind, yaw, flip, and rotation.
"""
if __name__ == '__main__':
    print(INSTRUCTION)
    for row, graph in zip(split_rows()['train'][:3], graphs('train')[:3], strict=True):
        nodes, edges = w.graph_fields(graph)
        attrs = list(dict.fromkeys((k, y.hex(), f, tuple(v.hex() for v in rot)) for _, _, _, _, k, y, f, rot in edges))
        print('Graph', row, 'bricks', len(nodes), 'contacts', len(edges))
        print(' '.join(f'{STEMS[stem]}/{color}' for stem, color in nodes))
        print('Attributes', attrs)
        print(' '.join(f'{a}.{p}>{b}.{q}:{attrs.index((k, y.hex(), f, tuple(v.hex() for v in rot)))}'
                       for a, p, b, q, k, y, f, rot in edges))
