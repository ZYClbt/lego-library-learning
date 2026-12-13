"""RQ3. Fit a local library over ordinary coding and replay its calls in selection order."""
import argparse
import json
from pathlib import Path

from src import wire as w
from src.ordinary import fit_dictionary
from src.data import INPUTS, OUT, save, study_graphs
from src.codec import measure
from src.rules import fit_families, fixed_types
from .proposals import entries, parse_panels
from .selection import matching_offers, select


def run(label: str, folder: Path) -> None:
    train = study_graphs("train")
    data = {row: w.graph_fields(g) for row, g in train.items()}
    dictionary = fit_dictionary(data.values())
    provenance, stats = None, {}
    if label != "symbolic":
        payload = json.loads((folder / f"{label}.json").read_text())
        provenance, stats = parse_panels(payload["panels"], train)
    items = list(entries(train, provenance))
    if provenance is not None:
        assert len(items) == len(provenance)
    candidates = fit_families(items)
    print(label, len(items), "distinct instances", len(candidates), "candidates", flush=True)
    costs, offers = matching_offers(items if label == "symbolic" else entries(train), candidates, data, dictionary)
    ids, library, plans, trace = select(candidates, costs, offers)
    base = measure(data, dictionary, {}, {}, [], {})
    fitted = measure(data, dictionary, library, {}, [], plans)
    assert sum(trace) == base["total_bits"] - fitted["total_bits"]
    rules = [candidates[i] for i in ids]
    test = {row: w.graph_fields(g) for row, g in study_graphs("test").items()}
    costs, offers = matching_offers(entries(study_graphs("test")), rules, test, dictionary)
    _, frozen, plans, _ = select(rules, costs, offers, frozen=True)
    assert frozen == library
    result = measure(test, dictionary, library, {}, [], plans)
    calls = [{"row": row, "rule": rule, "slots": [i-len(test[row][0]) for i in occ.slots[len(occ.nodes):]]}
             for row, (batch, _) in plans.items() for _, rule, _, occ in batch]
    definitions = [dict(topology=r.topology, expressions=r.exprs, fixed_types=fixed_types(r),
                        support_rows=sorted({row for row, _ in sources}))
                   for r, sources in rules]
    output = dict(label=label, validity=stats, distinct_instances=len(items), candidates=len(candidates),
                  rules=definitions, calls=calls, training_marginals=trace, training=fitted,
                  ordinary=measure(test, dictionary, {}, {}, [], {}), test=result)
    save(OUT / "rq3" / f"{label}.json", output)
    print(label, len(rules), "selected", result["total_bits"], "test bits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("symbolic", "qwen27", "gemma27"))
    parser.add_argument("--proposals", type=Path, default=INPUTS / "proposals")
    args = parser.parse_args()
    run(args.label, args.proposals)
