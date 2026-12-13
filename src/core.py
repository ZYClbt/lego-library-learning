"""Apply a frozen core library without changing its definitions."""
import json
from collections import defaultdict

from src import local as c, compositions, wire as w
from src.rules import Rule, fixed_types
from src.data import OUT, SPLIT, study_graphs
from src.codec import choose_calls, measure
from src.ordinary import fit_dictionary


def load_core(mode: str) -> tuple:
    manifest = json.loads((OUT / 'rq1' / mode / 'library.json').read_text())
    assert manifest['mode'] == mode and manifest['training_rows'] == SPLIT['train']
    c.base = []
    rules = {}
    for spec in manifest['rules']:
        rule = Rule(f"r{spec['id']:03}", c.nested(spec['topology']), tuple(spec['expressions']),
                    tuple(spec['columns']), '')
        assert fixed_types(rule) == spec['fixed_types']
        c.base.append(rule)
        rules[spec['id']] = c.fields(rule)
    c.defs = list(rules.values())
    helpers = {int(k):c.nested(v) for k,v in manifest['helpers'].items()}
    # Empty patterns have no ports and cannot match a nonempty role.
    c.pool = [helpers.get(i, ((), (), ())) for i in range(manifest['spatial_candidates'])]
    c.helpers.cache_clear()
    compositions = [(mode_id, tuple(a), tuple(b), tuple(tuple(v[:-1])+(bytes.fromhex(v[-1]),)
                     for v in seam)) for mode_id,a,b,seam in manifest['compositions']]
    return rules, helpers, compositions


def build_calls(selected: list, ids: list, rules: dict, helpers: dict) -> tuple:
    groups = c.load_records(selected, ids, c.stems)
    data = {row:w.graph_fields(g) for row,g in zip(ids,selected,strict=True)}
    offers = c.records(c.matching(groups), data)
    packed = defaultdict(list)
    wire_ids = list(rules)
    assert c.defs == list(rules.values())
    for gain, i, chosen, occ in c.pack(offers, set(range(len(rules))), set(helpers)):
        packed[occ.row].append((gain,wire_ids[i],chosen,occ))
    return data, packed


def evaluate(mode: str, split: str) -> tuple:
    rules, helpers, definitions = load_core(mode)
    dictionary = fit_dictionary(w.graph_fields(g) for g in study_graphs("train").values())
    graphs = study_graphs(split)
    data, calls = build_calls(list(graphs.values()), list(graphs), rules, helpers)
    states = compositions.initial(data, calls)
    options = compositions.options(states)
    for index, definition in enumerate(definitions):
        for row, hits in compositions.available_hits(states, options, definition).items():
            compositions.apply_hits(states[row], hits, index)
    plans = {}
    for row, graph in data.items():
        roots = [unit for _, unit in sorted(states[row].units.items()) if unit.sym[0] == "h"]
        plans[row] = choose_calls(graph, dictionary, rules, helpers, definitions, calls[row], roots)
    ordinary = measure(data, dictionary, {}, {}, [], {})
    learned = measure(data, dictionary, rules, helpers, definitions, plans)
    return ordinary, learned, plans
