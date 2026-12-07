"""Read the reported DSL-bit results, or reproduce the current model on CPU."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
ABLATIONS = EXPERIMENTS / "three_experiments"

def read(path: Path) -> dict:
    return json.loads(path.read_text())

def report() -> None:
    flat = read(EXPERIMENTS / "dsl_bits/metrics.json")["1_all"]
    historical = read(ABLATIONS / "layout_audit.json")["layout_2"]
    fresh = read(ABLATIONS / "fresh_results.json")
    cohorts = read(ROOT / "results/cohort_gallery/cohorts.json")["large"]["rows"]
    heldout = read(ROOT / "results/induced_graph_rules/summary.json")["heldout_rows"]
    new = read(ABLATIONS / "fresh_flat.json")["rows"]
    assert len(set(cohorts + heldout + new)) == 240
    for name, base, model, expected in (
        ("historical", flat, historical, (1325820, 163181, 164946)),
        ("fresh", fresh["flat"], fresh["layout_2"], (1413866, 168859, 171576)),
    ):
        actual = (base["raw"], base["net"], model["net"])
        assert actual == expected and base["verified"] == model["verified"] == 80
        assert model["total"] + model["net"] == base["raw"]
        print(f"{name}: primitive {base['raw']:,} bits | flat savings {base['net']:,} | "
              f"layout-chain savings {model['net']:,} | extra {model['delta']:+,} | decoded 80/80")

def reproduce(refit_flat: bool) -> None:
    if not (ROOT / "data/bricknet/sft.npz.xz").is_file():
        raise SystemExit("Missing data/bricknet/sft.npz.xz. See docs/project_handoff_zh.md.")
    cache = ROOT / ".cache/lego"
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "scripts"), env.get("PYTHONPATH")]))
    def run(path: str) -> None:
        print(f"Running {path}", flush=True)
        subprocess.run([sys.executable, str(EXPERIMENTS / path)], cwd=ROOT, env=env, check=True)
    if refit_flat:
        selector = cache / "select"
        subprocess.run([env.get("CXX", "c++"), "-O3", "-std=c++17",
                        str(EXPERIMENTS / "dsl_bits/selector.cpp"), "-o", str(selector)], check=True)
        env["LEGO_SELECTOR"] = str(selector)
        run("dsl_bits/run.py")
    for path in ["dsl_hierarchy/prepare.py", "three_experiments/cv.py",
                 "three_experiments/layout.py", "three_experiments/resegment.py",
                 "three_experiments/fresh.py", "three_experiments/confirm.py"]:
        run(path)
    report()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("report", "run"))
    parser.add_argument("--refit-flat", action="store_true", help="Relearn the lower library before the upper experiments")
    args = parser.parse_args()
    if args.action == "run":
        reproduce(args.refit_flat)
    elif args.refit_flat:
        parser.error("--refit-flat requires run")
    else:
        report()
