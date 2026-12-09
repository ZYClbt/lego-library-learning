"""Freeze at most ten coverage-based program-search proposals on the same three graphs."""
import hashlib
import json
import os
import sys
from language import HERE,RULES,prompt
from match import offers_for
sys.path.insert(0,os.path.join(HERE,'../server_baselines'))
from cohorts import graphs, split_rows
from streams import w


def main():
    coverage={name:set() for name in RULES}
    for row,g in zip(split_rows()['train'][:3],graphs('train')[:3],strict=True):
        for name,offers in offers_for(w.graph_fields(g),RULES).items():
            coverage[name].update((row,s) for _,_,slots in offers for group in slots for s in group)
    chosen,used,steps=[],set(),[]
    for _ in range(10):
        name=min((k for k in RULES if k not in chosen),key=lambda k:(-len(coverage[k]-used),
                 -len({r for r,_ in coverage[k]}),-len(coverage[k]),k))
        gain=len(coverage[name]-used)
        if not gain:
            break
        used.update(coverage[name])
        chosen.append(name)
        steps.append(gain)
    result=dict(frozen=chosen,training_rows=split_rows()['train'][:3],prompt_sha256=hashlib.sha256(prompt().encode()).hexdigest(),
                candidates_examined=len(RULES),marginal_target_contacts=steps,
                training_contacts={name:len(v) for name,v in coverage.items()})
    with open(os.path.join(HERE,'program_search.json'),'w') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    print(chosen,steps)


if __name__=='__main__':
    main()
