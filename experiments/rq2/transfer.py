"""RQ2. Verify full target coverage by executed calls in the paired panel."""
import argparse

from src.core import evaluate
from src.data import MODES, OUT, SPLIT, save, study_graphs


def run(mode: str) -> None:
    ordinary, library, plans = evaluate(mode, "transfer")
    graphs = study_graphs("transfer")
    targets = []
    counts = {"novel": 0, "familiar": 0, "both": 0}
    for pair in SPLIT["paired"]:
        row = pair["novel"]["row"]
        assert pair["familiar"]["row"] == row
        nodes = len(graphs[row]["part_ids"])
        local, roots = plans[row]
        calls = [dict(rule=rule, nodes=occ.nodes, slots=[i-nodes for i in occ.slots[len(occ.nodes):]])
                 for _, rule, _, occ in local]
        calls.extend(dict(composition=root.sym[1], nodes=root.nodes,
                          slots=[i for seam in root.seams for i in seam]) for root in roots)
        hits = []
        for kind in ("novel", "familiar"):
            slots = set(pair[kind]["slots"])
            used = [call for call in calls if slots.intersection(call["slots"])]
            full = slots <= {i for call in used for i in call["slots"]}
            counts[kind] += full
            hits.append(full)
            targets.append(dict(kind=kind, row=row, slots=sorted(slots), covered=full, calls=used))
        counts["both"] += all(hits)
    save(OUT / "rq2" / f"{mode}.json",
         dict(counts=counts, targets=targets, verified=library["verified"],
              total_bits=library["total_bits"], ordinary_bits=ordinary["total_bits"]))
    print(mode, counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=MODES)
    run(parser.parse_args().mode)
