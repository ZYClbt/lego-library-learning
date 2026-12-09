"""Greedily cover training contacts on the same panels given to the two models."""
from freeze import design, freeze
from language import RULES
from match import offers_for
import os, sys
from language import HERE
sys.path.insert(0,os.path.join(HERE,"../server_baselines"))
from cohorts import graphs, split_rows
from streams import w


def main():
    coverage={}
    for row,g in zip(split_rows()['train'],graphs('train'),strict=True):
        found=offers_for(w.graph_fields(g),RULES)
        coverage[row]={rule:{(row,i) for _,_,slots in matches for group in slots for i in group}
                       for rule,matches in found.items()}
    panels=[]
    for panel in design()[0]['panels']:
        groups={r:set().union(*(coverage[row].get(r,set()) for row in panel['rows'])) for r in RULES}
        chosen,used=[],set()
        for _ in range(10):
            name=min((r for r in RULES if r not in chosen),key=lambda r:(-len(groups[r]-used),
                     -len({row for row,_ in groups[r]}),-len(groups[r]),r))
            if not groups[name]-used:
                break
            used.update(groups[name])
            chosen.append(name)
        panels.append(dict(**panel,rules=chosen))
    freeze('program_search',panels,dict(method='greedy marginal target contact coverage',examined=len(RULES)))


if __name__=='__main__':
    main()
