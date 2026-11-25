"""Count held-out paired assemblies with familiar parts but unseen adjacent type pairs."""
import csv
import json
import os
from collections import Counter

from bricknet_dsl import DATA
from evaluate_library import RESULTS
from paired_rules import pairs
from stitch_ordered import load_rows
from subdue_library import index_program


def main() -> None:
    with open(os.path.join(DATA, "part_names.json")) as source:
        stems = list(json.load(source))
    familiar, adjacent = set(), set()
    for text in load_rows("train", list(range(80)), stems)[2]:
        parts, edges = index_program(text)
        familiar.update(stem for _, stem, _ in parts.values())
        for a, b, *_ in edges:
            adjacent.add(tuple(sorted((parts[a][1], parts[b][1]))))
    with open(os.path.join(RESULTS, "models.csv")) as source:
        rows = [int(row["val_row"]) for row in csv.DictReader(source)]
    models, combinations = 0, Counter()
    for text in load_rows("val", rows, stems)[2]:
        found = False
        for occurrences in pairs(text.splitlines()).values():
            for occurrence in occurrences:
                base, child = occurrence.values[0], occurrence.values[2]
                if {base, child} <= familiar and tuple(sorted((base, child))) not in adjacent:
                    combinations[base, child] += 1
                    found = True
        models += found
    print("Eligible val models:", models, "ordered type combinations:", len(combinations),
          "paired occurrences:", sum(combinations.values()), "most common:", combinations.most_common(3))


if __name__ == "__main__":
    main()
