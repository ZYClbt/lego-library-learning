"""Freeze two training partitions, lossless panel prompts and the two original testing cohorts."""
import hashlib
import json
import os
import sys
from language import HERE, prompt

sys.path.insert(0, os.path.join(HERE, '../server_baselines'))
from cohorts import split_rows, graphs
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
        for start in range(0, len(order), 8):
            rows = order[start:start+8]
            key = f'{seed}-{start//8:02d}'
            question = prompt('\n'.join(records[r] for r in rows))
            with open(os.path.join(CACHE, key+'.txt'), 'w') as out:
                out.write(question)
            panels.append(dict(key=key, rows=rows, sha256=hashlib.sha256(question.encode()).hexdigest()))
    cohorts = {k:splits[k] for k in ('historical','fresh')}
    assert len(training)==80 and len(panels)==20
    assert all(len(p['rows'])==8 for p in panels)
    for seed in (966,967):
        assert sorted(r for p in panels if p['key'].startswith(str(seed)) for r in p['rows'])==sorted(training)
    assert all(len(rows)==80 for rows in cohorts.values())
    assert len(set(training)|set(cohorts['historical'])|set(cohorts['fresh']))==240
    write_json(os.path.join(HERE,'design.json'),dict(panels=panels, cohorts=cohorts))


if __name__=='__main__':
    main()
