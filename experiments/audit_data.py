"""Validate the fixed cohorts against BrickNet records before fitting any rules."""
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np

from src.data import ROOT, SPLIT, study_graphs


def interfaces(graph: dict) -> dict:
    pairs = defaultdict(list)
    for index, (first, _, second, _) in enumerate(graph["edge_idx"]):
        if first != second:
            pairs[tuple(sorted((first, second)))].append(index)
    return pairs


def types(graph: dict, pair: tuple) -> tuple:
    return tuple(sorted(int(graph["part_ids"][i]) for i in pair))


def audit() -> None:
    archive = ROOT / "data/bricknet/sft.npz.xz"
    assert sha256(archive.read_bytes()).hexdigest() == "9e1b1173ef29bf9cc9d4108023efd52347f6bdfc68488ac3b72ef87a787bf9bc"
    rows, inventories, known = set(), set(), set()
    support = Counter()
    for split in ("train", "validation", "test", "transfer"):
        graphs = study_graphs(split)
        assert len(graphs) == 80 and rows.isdisjoint(graphs)
        rows.update(graphs)
        for graph in graphs.values():
            parts = tuple(sorted(map(int, graph["part_ids"])))
            assert parts not in inventories and 60 <= len(parts) <= 120
            assert np.mean(graph["edge_kind"] <= 1) >= 0.8
            inventories.add(parts)
            if split == "train":
                known.update(parts)
                support.update({types(graph, pair) for pair in interfaces(graph)})
            if split == "transfer":
                assert set(parts) <= known
    transfer = study_graphs("transfer")
    for pair in SPLIT["paired"]:
        assert pair["novel"]["row"] == pair["familiar"]["row"]
        for name, record in pair.items():
            graph = transfer[record["row"]]
            nodes = tuple(record["target"])
            key = types(graph, nodes)
            assert key[0] != key[1] and list(key) == record["types"]
            assert (support[key] == 0) == (name == "novel")
            assert support[key] == record["training_design_support"]
            assert interfaces(graph)[nodes] == record["slots"]
            for slot in record["slots"]:
                assert not graph["edge_kind"][slot] and not graph["edge_flip"][slot]
                assert not graph["edge_rot"][slot].any() and not np.signbit(graph["edge_rot"][slot]).any()
    print("Verified 320 disjoint designs and 160 paired targets.")


if __name__ == "__main__":
    audit()
