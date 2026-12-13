"""Build the three paper tables and intervals from complete lossless streams."""
import json
import os
from pathlib import Path

import numpy as np

RESULTS = Path(os.environ.get("LEGO_RESULTS", "results"))
MODES = ("fixed", "parameterized", "mixed")
LABELS = ("symbolic", "qwen27", "gemma27")


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def savings(ordinary: dict, method: dict) -> float:
    return 100 * (ordinary["total_bits"] - method["total_bits"]) / ordinary["total_bits"]


def interval(ordinary: dict, left: dict, right: dict) -> tuple:
    """Paired percentage-point difference with one header per resampled collection."""
    rows = list(ordinary["by_row"])
    # (10000, 80) int64 - shared bootstrap indices into the ordered test cohort.
    draws = np.random.default_rng(966).integers(len(rows), size=(10000, len(rows)))

    def total(stream: dict) -> np.ndarray:
        # (80,) int64 - one encoded body length in bits per design.
        bits = np.array([stream["by_row"][row] for row in rows], dtype=np.int64)
        header = stream["total_bits"] - bits.sum()
        return bits[draws].sum(axis=1) + header

    differences = 100 * (total(right) - total(left)) / total(ordinary)
    return tuple(np.quantile(differences, [0.025, 0.975]))


def contacts(result: dict) -> set:
    return {(call["row"], slot) for call in result["calls"] for slot in call["slots"]}


def build() -> str:
    rows = ["# Results", "", "## RQ1. Compression beyond ordinary coding", "",
            "| Library | Added bits | Train | Test | Test bits |",
            "|---|---:|---:|---:|---:|"]
    baselines = read("rq1/baselines")
    ordinary = baselines["test"]["ordinary"]
    libraries = {}
    for name in ("stitch", "dreamcoder", "subdue", *MODES):
        if name in MODES:
            train, test = (read(f"rq1/{name}/{split}")["library"] for split in ("train", "test"))
        else:
            train, test = (baselines[split][name] for split in ("train", "test"))
        libraries[name] = test
        cost = test["library_bits"] - ordinary["library_bits"]
        train_pct = savings(baselines["train"]["ordinary"], train)
        rows.append(f"| {name} | {cost:,} | {train_pct:.2f}% | {savings(ordinary, test):.2f}% | {test['total_bits']:,} |")
    mixed = libraries["mixed"]
    lo, hi = interval(ordinary, mixed, ordinary)
    rows.extend(["", f"Ordinary coding uses {ordinary['total_bits']:,} test bits. "
                 f"The mixed library saves {savings(ordinary, mixed):.2f}% (95% CI [{lo:.2f}, {hi:.2f}]%)."])
    lo, hi = interval(ordinary, libraries["parameterized"], mixed)
    rows.append(f"Parameterized minus mixed has a 95% interval of [{lo:.2f}, {hi:.2f}] percentage points.")
    rows.extend(["", "Stitch and local DreamCoder have no multi-record rules. "
                 "The SUBDUE subset was selected on training designs.", "",
                 "## RQ2. Transfer to unseen connections", "",
                 "| Library | Novel | Familiar | Both |", "|---|---:|---:|---:|"])
    for mode in MODES:
        counts = read(f"rq2/{mode}")["counts"]
        rows.append(f"| {mode} | {counts['novel']} | {counts['familiar']} | {counts['both']} |")
    rows += ["", "Each of 80 additional designs contributes one novel and one familiar brick pair. "
             "Coverage requires every contact of a target pair.", "",
             "## RQ3. Local proposals", "",
             "| Proposer | Candidates | Selected | Added bits | Test |", "|---|---:|---:|---:|---:|"]
    local = {name: read(f"rq3/{name}") for name in LABELS}
    for label, result in local.items():
        score = result["test"]
        cost = score["library_bits"] - ordinary["library_bits"]
        rows.append(f"| {label} | {result['candidates']:,} | {len(result['rules'])} | "
                    f"{cost:,} | {savings(ordinary, score):.2f}% |")
    rows += ["", "Validity is conditional on the 2–4 brick filter applied to the archived proposals. "
             "The original prompts allowed 2–6 bricks. No model was queried again.", "",
             "| Model | Outside range | Valid / in range | Distinct valid | Disconnected / invalid |",
             "|---|---:|---:|---:|---:|"]
    for label in LABELS[1:]:
        result = local[label]
        stats = result["validity"]
        n, k = stats["proposed"], stats["valid"]
        rows.append(f"| {label} | {stats['excluded_by_size']} | {k}/{n} ({100*k/n:.1f}%) | "
                    f"{result['distinct_instances']} | {stats['disconnected']}/{n-k} |")
    rows += ["", "Differences in test savings use 10,000 paired design resamples with frozen libraries.", ""]
    for first, second in [("qwen27", "symbolic"), ("qwen27", "gemma27"), ("symbolic", "gemma27")]:
        left, right = local[first]["test"], local[second]["test"]
        lo, hi = interval(ordinary, left, right)
        diff = savings(ordinary, left) - savings(ordinary, right)
        rows.append(f"- {first} minus {second} saved {diff:.2f} percentage points (95% CI [{lo:.2f}, {hi:.2f}]).")
    rows += ["", "| Compared with symbolic | Intersection | Union | Jaccard | LLM only | Symbolic only |",
             "|---|---:|---:|---:|---:|---:|"]
    symbolic = contacts(local["symbolic"])
    for label in LABELS[1:]:
        other = contacts(local[label])
        shared, union = len(symbolic & other), len(symbolic | other)
        rows.append(f"| {label} | {shared:,} | {union:,} | {100*shared/union:.1f}% | "
                    f"{len(other-symbolic)} | {len(symbolic-other)} |")
    rows += ["", "## Local rule reuse", "",
             "Each column counts rules used in at least that many distinct test designs.", ""]
    thresholds = (1, 2, 3, 5, 10, 20, 40, 60)
    rows.append("| Type | " + " | ".join(map(str, thresholds)) + " |")
    rows.append("|---|" + "---:|" * len(thresholds))
    calls = read("rq1/mixed/test")["calls"]
    for fixed, name in [(False, "Parameterized"), (True, "Fixed-type")]:
        counts = [len({c["row"] for c in calls if c["rule"] == rule["id"]})
                  for rule in read("rq1/mixed/library")["rules"] if rule["fixed_types"] == fixed]
        values = [str(sum(n >= t for n in counts)) for t in thresholds]
        rows.append(f"| {name} ({len(counts)}) | " + " | ".join(values) + " |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    (RESULTS / "README.md").write_text(build())
