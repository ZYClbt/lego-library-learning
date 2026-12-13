"""Fixed study cohorts and the external BrickNet catalogue."""
import importlib.util
import io
import json
import lzma
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from src import wire

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
OUT = Path(os.environ.get("LEGO_RESULTS", ROOT / "results"))
SPLIT = json.loads((INPUTS / "splits.json").read_text())
MODES = ("mixed", "fixed", "parameterized")


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    # One line per rule, call or target keeps large trace diffs reviewable.
    def encode(value):
        return json.dumps(value, default=lambda x: x.hex() if isinstance(x, bytes) else int(x))

    items = []
    for key, value in data.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            payload = "[\n    " + ",\n    ".join(map(encode, value)) + "\n  ]"
        else:
            payload = encode(value)
        items.append(f"{encode(key)}: {payload}")
    tmp.write_text("{\n  " + ",\n  ".join(items) + "\n}\n")
    tmp.replace(path)


def load_catalogue():
    # Import only catalogue and geometry, avoiding the optional collision scorer.
    root = Path(os.environ.get("BRICKNET_SOURCE", ROOT / ".cache/upstream/bricknet"))
    source = root / "src/bricknet"
    spec = importlib.util.spec_from_file_location("bricknet", source / "__init__.py",
                                                 submodule_search_locations=[str(source)])
    sys.modules["bricknet"] = importlib.util.module_from_spec(spec)
    from bricknet.data import load_catalog
    return load_catalog()


STEMS = list(load_catalogue().id_to_stem)
wire.catalog_setup(len(STEMS))


@lru_cache(maxsize=1)
def archive() -> dict:
    path = ROOT / "data/bricknet/sft.npz.xz"
    with lzma.open(path) as src, np.load(io.BytesIO(src.read())) as arrays:
        return dict(arrays)


def study_graphs(split: str) -> dict:
    rows = ([pair["novel"]["row"] for pair in SPLIT["paired"]]
            if split == "transfer" else SPLIT[split])
    arrays = archive()
    graphs = {}
    for row in rows:
        # (N, ...) node fields and (E, ...) ordered contact fields keep the source dtypes.
        graphs[row] = {}
        for key, values in arrays.items():
            if key.endswith("_ptr"):
                continue
            offsets = arrays["edge_ptr" if key.startswith("edge_") else "node_ptr"]
            graphs[row][key] = values[slice(*offsets[row:row+2])]
    return graphs
