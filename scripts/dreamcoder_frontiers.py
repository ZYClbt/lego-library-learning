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
    parser.add_argument("--seconds", type=int, default=120)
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
    with open(os.path.join(pilot, "models.jsonl")) as source:
        rows = [json.loads(line)["sft_row"] for line in source]
    frontiers = []
    for row in rows:
        with open(os.path.join(pilot, "programs", f"sft_{row}.lego")) as source:
            statements = ast.parse(source.read()).body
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
        task = Task(str(row), sequence, [])
        frontiers.append(Frontier([FrontierEntry(tail[0], logPrior=0., logLikelihood=0.)], task))
    print(f"Typed {len(frontiers)} complete programs with {len(primitives)} primitives", flush=True)
    def timeout(*_):
        raise SystemExit(f"DreamCoder induction exceeded {args.seconds} seconds")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(args.seconds)
    grammar, _ = FragmentGrammar.induceFromFrontiers(Grammar.uniform(list(primitives.values())),
                                                     frontiers, a=3, CPUs=1)
    signal.alarm(0)
    print("Inventions:", [str(p) for p in grammar.primitives if p.isInvented])


if __name__ == "__main__":
    main()
