"""Materialize the frozen row order used by the large-model benchmarks."""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from component_subset import arrays, get_graph
from large_structure_methods import ARCHIVE

CACHE = ".cache/lego/benchmark"
OUTPUT = "experiments/server_baselines"


def read_json(path: str):
    with open(path) as source:
        return json.load(source)


def split_rows() -> dict[str, list[int]]:
    return {
        "train": read_json("results/cohort_gallery/cohorts.json")["large"]["rows"],
        "historical": read_json("results/induced_graph_rules/summary.json")["heldout_rows"],
        "fresh": read_json("experiments/three_experiments/fresh_flat.json")["rows"],
    }


def cohort_path(split: str) -> str:
    return ARCHIVE if split == "train" else os.path.join(CACHE, split + ".npz")


def graphs(split: str) -> list[dict[str, np.ndarray]]:
    with np.load(cohort_path(split)) as source:
        batch = dict(source)
    return [get_graph(batch, i) for i in range(len(batch["node_ptr"]) - 1)]


if __name__ == "__main__":
    all_rows = split_rows()
    assert all(len(rows) == 80 for rows in all_rows.values())
    assert len(set(sum(all_rows.values(), []))) == 240
    data = arrays("sft")
    os.makedirs(CACHE, exist_ok=True)
    for split, rows in all_rows.items():
        batch = {}
        for key in ("node_ptr", "edge_ptr"):
            # (81,) original integer dtype - cumulative node or contact counts.
            offsets = data[key]
            lengths = offsets[np.add(rows, 1)] - offsets[rows]
            batch[key] = np.r_[0, np.cumsum(lengths)].astype(offsets.dtype)
        for key in sorted(data.keys() - {"node_ptr", "edge_ptr"}):
            offsets = data["edge_ptr" if key.startswith("edge_") else "node_ptr"]
            # (sum N or E, ...) original dtype - concatenated ordered graph field.
            batch[key] = np.concatenate([data[key][offsets[i]:offsets[i+1]] for i in rows])
        path = cohort_path(split)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, **batch)
        print(split, len(rows), path, flush=True)
