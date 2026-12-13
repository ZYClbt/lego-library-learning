"""Fit one RQ1 core library from training graphs only."""
import argparse
import json
from collections import defaultdict
from src import local as c, compositions, wire as w
from src.data import INPUTS, MODES, OUT, save, study_graphs
from src.rules import fit_families, fixed_types


def train(mode: str) -> dict:
    graphs = study_graphs('train')
    data = {row: w.graph_fields(g) for row, g in graphs.items()}
    groups = c.load_records(list(graphs.values()), list(graphs), c.stems)
    families = fit_families(
        (topology, ties, occ)
        for topology, entries in groups.items()
        for _, ties, occ in entries
    )
    support = {
        (rule.topology, rule.exprs): sorted({row for row, _ in sources})
        for rule, sources in families
    }
    general = [r for r, _ in families if not fixed_types(r)]
    fixed = [r for r, _ in families if fixed_types(r)]
    c.base = {'mixed': general + fixed, 'fixed': fixed, 'parameterized': general}[mode]
    c.defs = [c.fields(r) for r in c.base]
    print(mode, len(general), 'parameterized and', len(fixed), 'fixed-type candidates', flush=True)
    opts = c.matching(groups)
    ranked = c.discover(opts)
    seed = json.loads((INPUTS / 'initialization.json').read_text())
    history = [c.nested(p) for p in seed['helpers'] + seed['additional_helpers']]
    c.pool = list(dict.fromkeys(history + [p for val,p in ranked if val > 0]))[:26]
    extra = c.nested(seed['extra_pattern'])
    if extra not in c.pool:
        c.pool.append(extra)
    c.helpers.cache_clear()
    rr = c.records(opts, data)
    # Legacy IDs belong to the old candidate set. Only seed identical definitions
    # that independently passed the new training-only support requirement.
    historical = {(r.topology, r.exprs) for r in c.initial_proposals(groups) if r.name in seed['rule_ids']}
    warm_rules = {i for i, r in enumerate(c.base) if (r.topology, r.exprs) in historical}
    warm_helpers = {c.pool.index(p) for p in map(c.nested, seed['helpers'])}
    initial = [(warm_rules,warm_helpers), (set(range(len(c.base))),set(range(len(c.pool))))]
    print(mode, len(warm_rules), "eligible warm start rules", flush=True)
    print(mode, len(rr), 'call offers', len(c.pool), 'spatial candidates', flush=True)
    trials = []
    for start in initial:
        trials.append(c.select(rr, start))
        score, rules, helpers = trials[-1]
        print(mode, score, len(rules), len(helpers), flush=True)
    score, rules, helpers = max(trials, key=lambda trial:trial[0])
    assert len(rules) <= 256 and len(c.pool) <= 32
    # The 8-bit wire ID identifies a selected rule, not a search candidate.
    ids = {r: (j if max(rules) >= 256 else r) for j,r in enumerate(sorted(rules))}
    calls = defaultdict(list)
    for gain, r, hs, occ in c.pack(rr, rules, helpers):
        calls[occ.row].append((gain,ids[r],hs,occ))
    definitions, _, gains = compositions.learn(data, calls, [0,1])
    return dict(mode=mode, training_rows=list(data), candidate_count=len(c.base),
                fixed_type_candidates=sum(map(fixed_types,c.base)), spatial_candidates=len(c.pool),
                initial_scores=[t[0] for t in trials], local_net_bits=score, composition_gains=gains,
                rules=[dict(id=ids[r],candidate=r,topology=c.base[r].topology,expressions=c.base[r].exprs,
                            support_rows=support[c.base[r].topology, c.base[r].exprs],
                            columns=c.base[r].cols,fixed_types=fixed_types(c.base[r])) for r in sorted(rules)],
                helpers={i:c.pool[i] for i in sorted(helpers)}, compositions=definitions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=MODES)
    mode = parser.parse_args().mode
    save(OUT / "rq1" / mode / "library.json", train(mode))
