"""A memory lower bound for the pinned native three-hole Python proposer."""
import math
import os
import sys
import types

from cohorts import graphs, split_rows


def main(upstream: str) -> None:
    package = types.ModuleType("dreamcoder")
    package.__path__ = [os.path.join(os.path.abspath(upstream), "dreamcoder")]
    sys.modules["dreamcoder"] = package
    from dreamcoder.program import Application, Index

    graph = graphs("train")[0]
    parts, contacts = len(graph["part_ids"]), len(graph["edge_idx"])
    # Each positional argument is a primitive literal. Keyword fields add further choices.
    positions = 2*parts + 5*contacts
    # One Application per positional argument, two more for each seq(statement, tail).
    applications = positions + 2*(parts+contacts)
    # Any three positional holes keep the complete sequence root nontrivial and
    # give a distinct canonical tree. CanonicalVisitor allocates every Application anew.
    candidates = math.comb(positions, 3)
    shallow_bytes = sys.getsizeof(Application(Index(0), Index(1)))
    lower_bound = candidates * applications * shallow_bytes
    print(f"First training row {split_rows()['train'][0]}: {parts} parts, {contacts} contacts")
    print(f"{positions} positional leaves, {candidates:,} three-hole candidates")
    print(f">= {applications} applications per candidate at >= {shallow_bytes} bytes each")
    print(f">= {lower_bound / 2**40:.2f} TiB, excluding instance dictionaries, set and other candidates")


if __name__ == "__main__":
    main(sys.argv[1])
