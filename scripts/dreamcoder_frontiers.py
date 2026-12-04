"""Run the official DreamCoder Python fragment learner on complete ordered LEGO programs."""
import argparse
import ast
import json
import os
import signal
import sys
import types


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", help="Root directory of ellisk42/ec")
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--local-candidates", action="store_true", help="Bound candidate proposals to recurring local expressions.")
    parser.add_argument("--output", help="Directory for the frozen library and split summaries")
    parser.add_argument("--train-graphs", help="Use this cohort graph archive in place of pilot programs")
    args = parser.parse_args()
    # Import only the symbolic backend. Upstream's package initializer loads all domains.
    package = types.ModuleType("dreamcoder")
    package.__path__ = [os.path.join(os.path.abspath(args.upstream), "dreamcoder")]
    sys.modules["dreamcoder"] = package
    from dreamcoder.fragmentGrammar import FragmentGrammar
    from dreamcoder.frontier import Frontier, FrontierEntry
    from dreamcoder.grammar import Grammar
    from dreamcoder.program import Application, Primitive
    from dreamcoder.task import Task
    from dreamcoder.type import arrow, baseType

    pilot = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "bricknet", "pilot")
    primitives = {}

    def symbol(name, tp):
        if name not in primitives:
            primitives[name] = Primitive(name, tp, None)
        assert primitives[name].tp == tp
        return primitives[name]

    def call(name, arguments, result_type):
        argument_types = [tp for _, tp in arguments]
        tp = arrow(*argument_types, result_type) if arguments else result_type
        program = symbol(name, tp)
        for argument, _ in arguments:
            program = Application(program, argument)
        return program, result_type

    def literal(node, role):
        tp = baseType(role)
        if isinstance(node, ast.Tuple):
            return call("tuple3", [literal(element, "rotation_value") for element in node.elts], tp)
        return symbol(role + "_" + repr(ast.literal_eval(node)), tp), tp

    statement, sequence = baseType("statement"), baseType("sequence")
    if args.train_graphs:
        sys.setrecursionlimit(max(sys.getrecursionlimit(),20000))
        from bricknet_dsl import DATA, encode
        from component_subset import get_graph
        import numpy as np
        with np.load(args.train_graphs) as src:
            archive = dict(src)
        with open(os.path.join(DATA, "part_names.json")) as src:
            stems = list(json.load(src))
        texts = [encode(get_graph(archive,i),stems) for i in range(len(archive["node_ptr"])-1)]
        programs = enumerate(texts)
    else:
        with open(os.path.join(pilot, "models.jsonl")) as source:
            rows = [json.loads(line)["sft_row"] for line in source]
        def pilot_programs():
            for row in rows:
                with open(os.path.join(pilot, "programs", f"sft_{row}.lego")) as source:
                    yield row, source.read()
        programs = pilot_programs()
    def make_program(text):
        statements = ast.parse(text).body
        tail = call("nil", [], sequence)
        for stmt in reversed(statements):
            expr = stmt.value
            name = expr.func.id
            roles = ["handle", "part_id"] if name == "part" else ["handle", "port", "handle", "port", "family"]
            fields = [literal(node, role) for node, role in zip(expr.args, roles, strict=True)]
            for kw in expr.keywords:
                fields.append(call(kw.arg, [literal(kw.value, kw.arg + "_value")], baseType(kw.arg + "_field")))
            # DreamCoder primitives have fixed arity; retain optional keyword structure.
            signature = "_".join([name] + [kw.arg for kw in expr.keywords])
            tail = call("seq", [call(signature, fields, statement), tail], sequence)
        assert tail[0].infer() == sequence
        return tail[0]

    frontiers = []
    for row,text in programs:
        program = make_program(text)
        task = Task(str(row), sequence, [])
        frontiers.append(Frontier([FrontierEntry(program, logPrior=0., logLikelihood=0.)], task))
    print(f"Typed {len(frontiers)} complete programs with {len(primitives)} primitives", flush=True)
    def timeout(*_):
        raise SystemExit(f"DreamCoder induction exceeded {args.seconds} seconds")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(args.seconds)
    import dreamcoder.fragmentGrammar as backend
    if args.local_candidates:
        from dreamcoder_local import local_proposer
        backend.proposeFragmentsFromFrontiers = local_proposer()

    grammar, _ = FragmentGrammar.induceFromFrontiers(Grammar.uniform(list(primitives.values())),
                                                     frontiers, a=3, CPUs=1)
    signal.alarm(0)
    inventions = [p for p in grammar.primitives if p.isInvented]
    print("Inventions:", [str(p) for p in inventions], flush=True)
    if args.output:
        from dreamcoder_local import evaluate_library
        evaluate_library(args.output, inventions, make_program, args.train_graphs)


if __name__ == "__main__":
    main()
