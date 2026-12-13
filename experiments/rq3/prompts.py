"""Present two reproducible orderings of the complete training designs."""
from collections import defaultdict
import struct
import hashlib
from src.data import STEMS, study_graphs
from src.rules import MIN_BRICKS, MAX_BRICKS
from src import wire as w

QUESTION = (
    f'Study these complete LEGO designs. Identify recurring connected groups of {MIN_BRICKS} to '
    f'{MAX_BRICKS} bricks that could serve as reusable construction components. Look for repeated examples '
    f'in the same or different designs. You may choose any parts or topology. Give a short label, one '
    f'English sentence describing the structure or possible function, and actual instances with exact '
    f'design IDs and zero-based brick IDs. Prefer examples supported by several instances. Inspect '
    f'adjacency to confirm connectivity. All internal contacts must be ordinary stud contacts (kind 0, no '
    f'flip, zero rotation). External contacts are allowed. Return the components JSON object. Each '
    f'component has label, description, and instances with an actual design_id and a list of bricks. Return '
    f'at most six components, each with at most six instances. IDs are local to each design. Each brick row '
    f'gives its ID, part/color and neighboring brick IDs. IDs reflect only input order. Consecutive IDs '
    f'carry NO adjacency information. Contacts are source.port>destination.port:attributeIndex. Attributes '
    f'list kind, yaw, flip and rotation. The stud-neighbor column lists partners whose entire interface is '
    f'eligible. The other-neighbor column marks remaining partners, who cannot both belong to a nominated '
    f'group. Both brick and contact records retain their original order.\n'
)


def render(row, graph):
    nodes, edges = w.graph_fields(graph)
    attrs = [(k, y.hex(), flip, tuple(v.hex() for v in rot)) for _, _, _, _, k, y, flip, rot in edges]
    table = list(dict.fromkeys(attrs))
    pairs=defaultdict(list)
    for a,_,b,_,kind,_,flip,rotation in edges:
        pairs[tuple(sorted((a,b)))].append(kind==0 and not flip and struct.pack('>ddd',*rotation)==bytes(24))
    eligible,other=([set() for _ in nodes] for _ in range(2))
    for (a,b),flags in pairs.items():
        column=eligible if all(flags) else other
        column[a].add(b)
        column[b].add(a)
    rows=[f'{i} | {STEMS[stem]}/{color} | {sorted(eligible[i])} | {sorted(other[i])}' for i,(stem,color) in enumerate(nodes)]
    return '\n'.join((f'Design {row} attributes {table}', 'Contacts ' + ' '.join(f'{a}.{p}>{b}.{q}:{table.index(attr)}'
                          for (a,p,b,q,*_), attr in zip(edges, attrs, strict=True)),
                      f'Design {row} brick ID | part/color | stud-neighbors | other-neighbors',*rows))



def prompts():
    training = study_graphs('train')
    records = {row:render(row,g) for row,g in training.items()}
    for seed in (966, 967):
        order = sorted(training, key=lambda row: hashlib.sha256(f'{seed}/{row}'.encode()).hexdigest())
        for start in range(0, 80, 8):
            rows = order[start:start+8]
            key = f'{seed}-{start//8:02d}'
            prompt = QUESTION + '\n'.join(records[row] for row in rows) + (
                '\nNow return the JSON. To form each instance, start at a brick row and copy a brick ID from its stud-neighbors column. '
                'Add each further ID from the stud-neighbors of a member already selected. Check that no two members are other-neighbors. '
                'Use the same procedure for every cited instance. A short, verified answer is preferred to guessing. '
                f'The eight allowed design IDs are {rows}. Copy the design ID printed directly over the brick rows you inspected. '
                'Briefly describe only what the named bricks and links support.')
            yield key, rows, prompt
