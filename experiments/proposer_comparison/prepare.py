"""Freeze two training partitions, lossless panel prompts and four testing cohorts."""
import hashlib
import json
import os
import sys
from language import HERE, prompt

sys.path.insert(0, os.path.join(HERE, '../server_baselines'))
from cohorts import split_rows, graphs
from component_subset import arrays, get_graph
from streams import STEMS, w

CACHE = '.cache/lego/benchmark/panels'


def write_json(path, value):
    with open(path + '.tmp', 'w') as out:
        json.dump(value, out, indent=2)
        out.write('\n')
    os.replace(path + '.tmp', path)


def rank(seed, row):
    return hashlib.sha256(f'{seed}/{row}'.encode()).hexdigest()


def render(row, graph):
    nodes, edges = w.graph_fields(graph)
    attrs = [(k, y.hex(), flip, tuple(v.hex() for v in rot)) for _, _, _, _, k, y, flip, rot in edges]
    table = list(dict.fromkeys(attrs))
    return '\n'.join((f'Graph {row} bricks {len(nodes)} contacts {len(edges)}',
                      ' '.join(f'{STEMS[s]}/{c}' for s, c in nodes), f'Attributes {table}',
                      ' '.join(f'{a}.{p}>{b}.{q}:{table.index(attr)}'
                               for (a,p,b,q,*_), attr in zip(edges, attrs, strict=True))))


def main():
    os.makedirs(CACHE, exist_ok=True)
    splits = split_rows()
    training = dict(zip(splits['train'], graphs('train'), strict=True))
    records = {r: render(r, g) for r, g in training.items()}
    panels = []
    for seed in (966, 967):
        order = sorted(training, key=lambda r: rank(seed, r))
        for start in range(0, len(order), 4):
            rows = order[start:start+4]
            key = f'{seed}-{start//4:02d}'
            question = prompt('\n'.join(records[r] for r in rows))
            with open(os.path.join(CACHE, key+'.txt'), 'w') as out:
                out.write(question)
            panels.append(dict(key=key, rows=rows, sha256=hashlib.sha256(question.encode()).hexdigest()))
    novel = json.load(open(os.path.join(HERE, '../novel_pairs/split.json')))
    used = set(sum(splits.values(), []))
    for arm in ('pairs', 'within'):
        used.update(p[k]['row'] for p in novel[arm] for k in ('novel', 'familiar'))
    full = arrays('sft')
    def inventory(g):
        return tuple(sorted(map(int, g['part_ids'])))
    inventories = {inventory(get_graph(full, r)) for r in used}
    holdout = []
    for r in sorted(range(len(full['node_ptr'])-1), key=lambda r: rank(968,r)):
        if r in used or not 60 <= full['node_ptr'][r+1]-full['node_ptr'][r] <= 120:
            continue
        g = get_graph(full, r)
        kinds = g['edge_kind']
        inv = inventory(g)
        if not len(kinds) or 5*(kinds<=1).sum() < 4*len(kinds) or inv in inventories:
            continue
        holdout.append(r)
        inventories.add(inv)
        if len(holdout)==320:
            break
    assert len(training)==80 and len(holdout)==320
    cohorts = {f'new{i//80+1}':holdout[i:i+80] for i in range(0,320,80)}
    cohorts.update({k:splits[k] for k in ('historical','fresh')})
    write_json(os.path.join(HERE,'design.json'),dict(panels=panels, cohorts=cohorts))


if __name__=='__main__':
    main()
