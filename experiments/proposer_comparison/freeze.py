"""Freeze at most ten rules by panel vote, then rank points, then canonical spelling."""
from collections import Counter
import hashlib
import json
import os
from language import HERE, RULES


def design():
    with open(os.path.join(HERE,'design.json'), 'rb') as source:
        data = source.read()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def save(path, value):
    with open(path+'.tmp','w') as out:
        json.dump(value,out,indent=2)
        out.write('\n')
    os.replace(path+'.tmp',path)


def freeze(label, panels, metadata):
    manifest, digest = design()
    assert [p['sha256'] for p in panels] == [p['sha256'] for p in manifest['panels']]
    counts, points = Counter(), Counter()
    for panel in panels:
        names = panel['rules']
        assert len(names)<=10 and len(set(names))==len(names) and set(names)<=RULES.keys()
        counts.update(names)
        points.update({rule:10-i for i,rule in enumerate(names)})
    names = sorted(counts,key=lambda r:(-counts[r],-points[r],r))[:10]
    save(os.path.join(HERE,label+'.json'),dict(design_sha256=digest,settings=metadata,
         frozen=names,panel_votes=counts,rank_points=points,panels=panels))
