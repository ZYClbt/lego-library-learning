"""Offline regression tests for the submitted libraries and paper tables."""
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.report import RESULTS, build, contacts, read
from experiments.rq3.proposals import validate
from src.rules import MAX_BRICKS, MIN_BRICKS, Occurrence, fit_families, partition

INPUTS = Path("inputs")
SPLIT = json.loads((INPUTS / "splits.json").read_text())


class PaperTests(unittest.TestCase):
    def test_cohorts(self):
        groups = [set(SPLIT[k]) for k in ("train", "validation", "test")]
        groups.append({entry["novel"]["row"] for entry in SPLIT["paired"]})
        self.assertEqual([len(group) for group in groups], [80] * 4)
        self.assertEqual(len(set().union(*groups)), 320)
        for pair in SPLIT["paired"]:
            self.assertEqual(pair["novel"]["row"], pair["familiar"]["row"])
            self.assertEqual(pair["novel"]["training_design_support"], 0)
            self.assertGreater(pair["familiar"]["training_design_support"], 0)

    def test_cross_design_support(self):
        topology = (3, ((0, 1), (2, 1)))

        def example(row, types, start):
            fields = tuple(map(repr, types)) + ("2", "3", "4", "0", "0", "0.0", "0", "0", "0.0")
            occurrence = Occurrence(row, tuple(range(start, start+3)), (), fields)
            return topology, partition(types), occurrence

        first = example(1, "ABA", 0)
        self.assertFalse(fit_families([first, example(1, "CDC", 3)]))
        [(rule, sources)] = fit_families([first, example(2, "CDC", 0)])
        self.assertEqual(rule.exprs[:3], (0, 1, 0))
        self.assertEqual(len(sources), 2)

    def test_boundaries(self):
        self.assertEqual((MIN_BRICKS, MAX_BRICKS), (2, 4))
        # (4, 4) int32 - source brick, port, destination brick, port for a five-node path.
        edges = np.array([[i, 0, i+1, 0] for i in range(4)], dtype=np.int32)
        # (4, 3) float64 - positive-zero rotations of four stud contacts.
        rotations = np.zeros((4, 3), dtype=np.float64)
        designs = {0: dict(part_ids=range(5), edge_idx=edges, edge_kind=[0]*4,
                           edge_flip=[False]*4, edge_rot=rotations)}

        def error(ids):
            return validate(dict(design_id=0, bricks=ids), [0], designs)

        self.assertIsNone(error([0, 1]))
        self.assertIsNone(error([0, 1, 2, 3]))
        self.assertEqual(error([0, 2]), "disconnected")
        self.assertEqual(error([1, 1]), "brick_ids")
        self.assertEqual(error([0]), "brick_list")
        self.assertEqual(error([0, 1, 2, 3, 4]), "brick_list")

    def test_filtered_inputs(self):
        for model, valid, distinct, excluded, disconnected in [
            ("qwen27", 389, 374, 2, 87), ("gemma27", 76, 67, 6, 152)
        ]:
            panels = json.loads((INPUTS / "proposals" / f"{model}.json").read_text())["panels"]
            self.assertEqual(len(panels), 20)
            for start in (0, 10):
                rows = [r for p in panels[start:start+10] for r in p["rows"]]
                self.assertEqual(sorted(rows), sorted(SPLIT["train"]))
            groups = [item for p in panels for part in p["components"] for item in part["instances"]]
            self.assertTrue(all(2 <= len(item["bricks"]) <= 4 for item in groups))
            result = read(f"rq3/{model}")
            counts = result["validity"]
            self.assertEqual(counts["excluded_by_size"], excluded)
            self.assertEqual(counts["proposed"], len(groups))
            self.assertEqual(counts["valid"], valid)
            self.assertEqual(counts["disconnected"], disconnected)
            self.assertEqual(result["distinct_instances"], distinct)

    def check_stream(self, stream, split):
        self.assertEqual(stream["verified"], 80)
        self.assertEqual(set(map(int, stream["by_row"])), set(SPLIT[split]))
        self.assertEqual(stream["body_bits"], sum(stream["by_row"].values()))
        self.assertEqual(stream["total_bits"], sum(stream[k] for k in
                         ("body_bits", "library_bits", "dictionary_bits", "count_bits")))

    def check_support(self, rules):
        for rule in rules:
            rows = set(rule["support_rows"])
            self.assertGreaterEqual(len(rows), 2)
            self.assertTrue(rows <= set(SPLIT["train"]))
            self.assertIn(rule["topology"][0], (2, 3, 4))

    def test_core(self):
        for mode, bits, definitions in [("fixed", 922023, 35409), ("parameterized", 857514, 24473),
                                         ("mixed", 867184, 33992)]:
            library = read(f"rq1/{mode}/library")
            self.assertEqual(library["training_rows"], SPLIT["train"])
            self.assertEqual(library["local_net_bits"], max(library["initial_scores"]))
            self.check_support(library["rules"])
            self.assertLessEqual(len(library["rules"]), 256)
            for split in ("train", "test"):
                result = read(f"rq1/{mode}/{split}")
                for k in ("ordinary", "library"):
                    self.check_stream(result[k], split)
                self.assertEqual(result["ordinary"], read("rq1/baselines")[split]["ordinary"])
            self.assertEqual(result["ordinary"]["total_bits"], 924909)
            self.assertEqual(result["library"]["total_bits"], bits)
            self.assertEqual(result["library"]["library_bits"]-result["ordinary"]["library_bits"], definitions)

    def test_baselines(self):
        result = read("rq1/baselines")
        self.assertEqual((result["discovered"], result["selected"]), (1465, 377))
        for split in ("train", "test"):
            for stream in result[split].values():
                self.check_stream(stream, split)
            for method in ("stitch", "dreamcoder"):
                self.assertEqual(result[split][method], result[split]["ordinary"])
        self.assertEqual(result["test"]["subdue"]["total_bits"], 947447)

    def test_transfer(self):
        for mode, expected in [("fixed", (0, 3, 0)), ("parameterized", (19, 25, 7)), ("mixed", (17, 22, 5))]:
            transfer = read(f"rq2/{mode}")
            self.assertEqual(transfer["verified"], 80)
            truth = {(pair[k]["row"], k): pair[k]["slots"] for pair in SPLIT["paired"]
                     for k in ("novel", "familiar")}
            hits = {"novel": set(), "familiar": set()}
            for target in transfer["targets"]:
                row, kind = target["row"], target["kind"]
                slots = set(truth.pop((row, kind)))
                consumed = {i for call in target["calls"] for i in call["slots"]}
                self.assertEqual(slots <= consumed, target["covered"])
                if target["covered"]:
                    hits[kind].add(row)
            self.assertFalse(truth)
            a, b = hits.values()
            self.assertEqual((len(a), len(b), len(a & b)), expected)
            self.assertEqual(tuple(transfer["counts"][k] for k in ("novel", "familiar", "both")), expected)

    def test_local_libraries(self):
        covered = {}
        for label, expected in [("symbolic", (3513, 20, 883659)), ("qwen27", (58, 10, 882204)),
                                ("gemma27", (17, 5, 887399))]:
            result = read(f"rq3/{label}")
            self.check_stream(result["test"], "test")
            self.check_stream(result["training"], "train")
            self.check_support(result["rules"])
            self.assertEqual(result["ordinary"], read("rq1/mixed/test")["ordinary"])
            self.assertEqual((result["candidates"], len(result["rules"]), result["test"]["total_bits"]), expected)
            self.assertEqual(sum(result["training_marginals"]),
                             read("rq1/mixed/train")["ordinary"]["total_bits"] - result["training"]["total_bits"])
            covered[label] = contacts(result)
            self.assertEqual(len(covered[label]), sum(len(c["slots"]) for c in result["calls"]))
        for label, expected in [("qwen27", (4161, 4601)), ("gemma27", (3706, 4617))]:
            a, b = covered["symbolic"], covered[label]
            self.assertEqual((len(a & b), len(a | b)), expected)

    def test_report(self):
        self.assertEqual((RESULTS / "README.md").read_text(), build())
