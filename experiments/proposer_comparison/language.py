"""The complete common rule language and literal prompt for both proposers."""
import itertools
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = {
    'pair': ((0, 1),), 'chain2': ((0, 1), (1, 2)), 'chain3': ((0, 1), (1, 2), (2, 3)),
    'fork': ((0, 1), (0, 2)), 'merge': ((1, 0), (2, 0)), 'fork_chain': ((0, 1), (0, 2), (2, 3)),
}
RULES = {f'COPY/{shape}/{minimum}': (shape, minimum) for shape, minimum in itertools.product(SHAPES, (1, 2, 4))}
RULES.update({f'RUN/{a}/{b}/{m}': (a, b, m) for a,b,m in itertools.product((1,2,4), (-4,-2,-1,1,2,4), (2,3,4))})

def prompt(records: str) -> str:
    return """You are proposing reusable executable LEGO construction rules. Study all eight complete training graphs below.
You have up to TEN proposals. Choose rules likely to save storage on other designs. A useful library can combine
multi-brick constructions and contact coding. Avoid redundant variants when a more general rule suffices.
Return exactly one JSON array of up to ten distinct quoted rule strings, in priority order. No explanation.
Allowed grammar (case sensitive, no spaces):
COPY/shape/m. shape: pair (0>1), chain2 (0>1>2), chain3 (0>1>2>3), fork (0>1,0>2),
merge (1>0,2>0), fork_chain (0>1,0>2,2>3). m is 1, 2, or 4. Within a design, two node-disjoint
copies must have identical part and color for corresponding bricks and identical full directed stud-contact
lists and attributes for corresponding links. Each link has at least m contacts. External contacts may differ.
RUN/a/b/m. On one pair of bricks there are at least m directed stud contacts (m is 2, 3, or 4).
Sorted by source port, their ports step by a on the source (1, 2, or 4) and by b on the destination
(-4, -2, -1, 1, 2, or 4). Yaw is constant, flip false, rotation zero. All links in both
operations exclude pairs with any reverse-direction or non-stud contact. Uncovered records are stored.
Your input uses attribute kind 0 for stud contacts. Pick only rules justified by these graphs.
Brick IDs are zero-based positions in the brick list, shown as part/color. Each contact is sourceBrick.port>destinationBrick.port:attributeID. Both lists retain input order. Attribute tuples store kind, yaw, flip and rotation.
""" + records
