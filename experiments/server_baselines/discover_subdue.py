"""Discover exact attributed SUBDUE patterns on the 80 frozen training rows."""
import json
import os
import sys

from cohorts import OUTPUT, graphs, read_json
from component_subset import lines_for
from subdue_library import index_program, training_graph, translate


def discover(upstream_src: str) -> None:
    sys.path.insert(0, os.path.abspath(upstream_src))
    import Graph
    import Parameters
    import Subdue

    stems = list(read_json("data/bricknet/part_names.json"))
    indices = [index_program("\n".join(lines_for(graph, stems))) for graph in graphs("train")]
    graph = Graph.Graph()
    graph.load_from_json(training_graph(indices))
    params = Parameters.Parameters()
    params.set_defaults_for_graph(graph)
    params.maxSize = len(graph.edges)
    params.numBest = sys.maxsize
    print("Training graph edges", len(graph.edges), "expansion budget", params.limit,
          "beam", params.beamWidth, "all discovered patterns retained", flush=True)
    patterns = Subdue.DiscoverPatterns(params, graph)
    templates = [translate(p, f"sg{i}") for i, p in enumerate(patterns)]
    with open(os.path.join(OUTPUT, "subdue_patterns.json"), "w") as out:
        json.dump([template[1:3] for template in templates], out, separators=(",", ":"))
        out.write("\n")
    print("Patterns", len(templates), "largest contact count", max(len(t[2]) for t in templates), flush=True)


if __name__ == "__main__":
    discover(sys.argv[1])
