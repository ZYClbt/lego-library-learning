"""Mine exact directed, attributed patterns in the disjoint training graphs."""
import ast
from collections import defaultdict
import json
import sys

from .common import UPSTREAM, programs, save


def records() -> list[dict]:
    rows = []
    for index, program in enumerate(programs()):
        contacts = defaultdict(list)
        for slot, (op, args, fields) in enumerate(program):
            if op == "part":
                handle, stem = args
                rows.append({"vertex": {"id": f"{index}:{handle}",
                                        "attributes": {"stem": stem, "color": fields["color"]}}})
            else:
                a, pa, b, pb, kind = args
                contacts[a, b, pa, pb, kind, repr(fields)].append(slot)
        # Preserve first occurrence order and separate parallel contact IDs.
        for (a, b, *label), slots in contacts.items():
            for slot in slots:
                rows.append({"edge": {"id": f"{index}:{slot}", "source": f"{index}:{a}",
                                      "target": f"{index}:{b}", "directed": "true",
                                      "attributes": {"fields": repr(tuple(label))}}})
    return rows


def template(pattern) -> tuple:
    vertices = list(pattern.definition.vertices.values())
    labels = [(v.attributes["stem"], v.attributes["color"]) for v in vertices]
    edges = [(vertices.index(e.source), vertices.index(e.target), *ast.literal_eval(e.attributes["fields"]))
             for e in pattern.definition.edges.values()]
    return labels, edges


def main() -> None:
    sys.path.insert(0, str(UPSTREAM / "subdue/src"))
    import Graph
    import Parameters
    import Subdue

    graph = Graph.Graph()
    graph.load_from_json(records())
    params = Parameters.Parameters()
    params.set_defaults_for_graph(graph)
    params.maxSize = len(graph.edges)
    params.numBest = sys.maxsize
    patterns = Subdue.DiscoverPatterns(params, graph)
    rows = [json.dumps(template(p)) for p in patterns]
    save("subdue.json", "[\n  " + ",\n  ".join(rows) + "\n]\n")


if __name__ == "__main__":
    main()
