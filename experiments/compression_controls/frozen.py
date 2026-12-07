"""Recreate the frozen construction library and call sites from the training rows."""
import importlib.util
import os
import pickle
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "server_baselines"))
from cohorts import CACHE, graphs, read_json, split_rows


def load_geometry_source(path: str) -> None:
    # The package root also imports a collision scorer. Only the published catalogue
    # and geometry modules are dependencies of the frozen spatial decoder.
    package_dir = os.path.join(path, "src/bricknet")
    spec = importlib.util.spec_from_file_location("bricknet", os.path.join(package_dir, "__init__.py"),
                                                  submodule_search_locations=[package_dir])
    package = importlib.util.module_from_spec(spec)
    sys.modules["bricknet"] = package
    from bricknet.data import load_catalog
    package.load_catalog = load_catalog


if os.environ.get("BRICKNET_SOURCE"):
    load_geometry_source(os.environ["BRICKNET_SOURCE"])
sys.path.insert(0, os.path.join(ROOT, "experiments", "three_experiments"))
import layout
from bricknet.data import load_catalog

c = layout.c
w = c.w
FOLDER = "experiments/compression_controls"


def data_path(split: str) -> str:
    return os.path.join(CACHE, f"controls_{split}.pkl")


def upper_definitions() -> list:
    serialized = read_json("experiments/three_experiments/layout.json")["2"]["defs"]
    return [(mode, tuple(a), tuple(b), tuple(tuple(v[:-1]) + (bytes.fromhex(v[-1]),) for v in seam))
            for mode, a, b, seam in serialized]


def root_calls(data: dict, calls: dict, definitions: list) -> dict:
    layout.family = 2
    states = c.initial(data, calls)
    options = c.options(states)
    for index, definition in enumerate(definitions):
        for row, hits in c.available_hits(states, options, definition).items():
            c.apply_hits(states[row], hits, index)
    return {row: [unit for _, unit in sorted(state.units.items()) if unit.sym[0] == "h"]
            for row, state in states.items()}


def prepare() -> None:
    from collections import defaultdict
    assert tuple(c.stems) == load_catalog().id_to_stem
    frozen = read_json("experiments/dsl_bits/frozen.json")
    c.pool = list(map(c.nested, frozen["patterns"]))
    c.target_id = frozen["target_id"]
    rules = set(frozen["policies"]["all"]["rules"])
    helpers = set(frozen["policies"]["all"]["helpers"])
    for split, rows in split_rows().items():
        designs = graphs(split)
        data = {row: w.graph_fields(g) for row, g in zip(rows, designs, strict=True)}
        groups, _ = c.load_records(designs, rows, c.stems)
        if split == "train":
            c.base = c.propose(groups)
            c.defs = [c.fields(rule) for rule in c.base]
        options = c.matching(groups)
        offers = c.records([v if i in rules else [] for i, v in enumerate(options)], data)
        by_row = defaultdict(list)
        for item in c.pack(offers, rules, helpers):
            by_row[item[3].row].append(item)
        payload = data, dict(by_row), {i: c.defs[i] for i in rules}, {i: c.pool[i] for i in helpers}
        path = data_path(split)
        with open(path + ".tmp", "wb") as out:
            pickle.dump(payload, out)
        os.replace(path + ".tmp", path)
        print(split, "frozen local calls", sum(map(len, by_row.values())), flush=True)


def dataset(split: str) -> tuple:
    with open(data_path(split), "rb") as source:
        return pickle.load(source)


if __name__ == "__main__":
    prepare()
