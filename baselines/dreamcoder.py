"""DreamCoder local proposals with full-program grammar scoring."""
from collections import Counter, defaultdict
import sys
import types

from .common import UPSTREAM, definition, programs, save


def local_proposer():
    from dreamcoder.fragmentUtilities import proposeFragmentsFromProgram

    rounds = 0

    def propose(frontiers, arity, CPUs):
        nonlocal rounds
        rounds += 1
        if rounds > 3:
            return []
        counts, models = Counter(), defaultdict(set)
        for row, frontier in enumerate(frontiers):
            for _, term in frontier.entries[0].program.walkUncurried():
                head, fields = term.applicationParse()
                if fields and head.isPrimitive and head.name.startswith(("part_", "connect_")):
                    counts[term] += 1
                    models[term].add(row)
        seeds = sorted(counts, key=lambda t: (-counts[t], str(t)))[:96]
        support, frequency = defaultdict(set), Counter()
        for seed in seeds:
            for fragment in proposeFragmentsFromProgram(seed, arity):
                head, fields = fragment.applicationParse()
                if head.isPrimitive and len(fields) == len(head.tp.functionArguments()):
                    support[fragment].update(models[seed])
                    frequency[fragment] += counts[seed]
        eligible = [f for f in frequency if len(support[f]) >= 2 and f.wellTyped()]
        return sorted(eligible, key=lambda f: (-frequency[f], -len(support[f]), str(f)))[:2]

    return propose


def frontiers_and_grammar():
    from dreamcoder.frontier import Frontier, FrontierEntry
    from dreamcoder.grammar import Grammar
    from dreamcoder.program import Application, Primitive
    from dreamcoder.task import Task
    from dreamcoder.type import arrow, baseType

    primitives = {}

    def call(name, args, result):
        tp = arrow(*(t for _, t in args), result) if args else result
        if name not in primitives:
            primitives[name] = Primitive(name, tp, None)
        term = primitives[name]
        assert term.tp == tp
        for argument, _ in args:
            term = Application(term, argument)
        return term, result

    def literal(value, role):
        if isinstance(value, tuple):
            return call("tuple3", [literal(v, "rotation_value") for v in value], baseType(role))
        return call(f"{role}_{value!r}", [], baseType(role))

    sequence, statement = baseType("sequence"), baseType("statement")
    frontiers = []
    for row, program in enumerate(programs()):
        tail = call("nil", [], sequence)
        for name, args, fields in reversed(program):
            roles = ("handle", "part_id") if name == "part" else ("handle", "port", "handle", "port", "family")
            terms = [literal(v, role) for v, role in zip(args, roles, strict=True)]
            for key, value in fields.items():
                terms.append(call(key, [literal(value, key + "_value")], baseType(key + "_field")))
            # A typed primitive has a fixed arity, including its optional fields.
            operation = call("_".join([name, *fields]), terms, statement)
            tail = call("seq", [operation, tail], sequence)
        assert tail[0].infer() == sequence
        entry = FrontierEntry(tail[0], logPrior=0., logLikelihood=0.)
        frontiers.append(Frontier([entry], Task(str(row), sequence, [])))
    return frontiers, Grammar.uniform(list(primitives.values()))


def expression(term, names: dict, arity: int) -> str | tuple:
    head, args = term.applicationParse()
    if head.isIndex:
        return "#" + str(arity - 1 - head.i)
    if head.isInvented:
        name = names[head]
    elif not args and head.name != "nil":
        # Literal names have the form <type>_<value>, including types such as part_id.
        name = head.name.removeprefix(str(head.tp) + "_")
    else:
        name = head.name.split("_")[0]
    return (name, *(expression(a, names, arity) for a in args)) if args else name


def library(inventions: list) -> str:
    names = {term: f"dc{i}" for i, term in enumerate(inventions)}
    definitions = []
    for term in inventions:
        body, arity = term.body, 0
        while body.isAbstraction:
            body, arity = body.body, arity + 1
        definitions.append(definition(names[term], arity, expression(body, names, arity)))
    return "".join(definitions)


def main() -> None:
    # Load just the symbolic backend, without the upstream domain registry.
    package = types.ModuleType("dreamcoder")
    package.__path__ = [str(UPSTREAM / "dreamcoder/dreamcoder")]
    sys.modules["dreamcoder"] = package
    import dreamcoder.fragmentGrammar as backend

    sys.setrecursionlimit(20000)
    backend.proposeFragmentsFromFrontiers = local_proposer()
    frontiers, initial = frontiers_and_grammar()
    grammar, _ = backend.FragmentGrammar.induceFromFrontiers(initial, frontiers, a=3, CPUs=1)
    save("dreamcoder.lego", library([p for p in grammar.primitives if p.isInvented]))


if __name__ == "__main__":
    main()
