"""RQ1. Compare each frozen library against ordinary coding on the same designs."""
import argparse

from src.core import evaluate
from src.data import MODES, OUT, save


def run(mode: str) -> None:
    for split in ("train", "test"):
        ordinary, library, plans = evaluate(mode, split)
        calls = [{"row": row, "rule": rule, "bricks": occ.nodes}
                 for row, (local, _) in plans.items() for _, rule, _, occ in local]
        save(OUT / "rq1" / mode / f"{split}.json",
             {"ordinary": ordinary, "library": library, "calls": calls})
        print(mode, split, ordinary["total_bits"], library["total_bits"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=MODES)
    run(parser.parse_args().mode)
