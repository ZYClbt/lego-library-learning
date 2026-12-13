"""Learn abstractions over complete ordered LEGO programs with Stitch."""
import re

from .common import Statement, definition, programs, save


def literal(value) -> str:
    if isinstance(value, tuple):
        return "(tuple3 " + " ".join(map(repr, value)) + ")"
    return repr(value)


def ordered(program: list[Statement]) -> str:
    terms = []
    for name, args, fields in program:
        values = [literal(arg) for arg in args]
        values.extend(f"({key} {literal(value)})" for key, value in fields.items())
        terms.append(f"(seq ({name} {' '.join(values)}) ")
    return "".join(terms) + "nil" + ")" * len(terms)


def parse(body: str) -> tuple | str:
    stack = [[]]
    for token in re.findall(r"\(|\)|[^()\s]+", body):
        if token == "(":
            stack.append([])
        elif token == ")":
            group = tuple(stack.pop())
            stack[-1].append(group)
        else:
            stack[-1].append(token)
    (root,), = stack
    return root


def main() -> None:
    import stitch_core

    result = stitch_core.compress([ordered(p) for p in programs()], iterations=13,
                                   max_arity=3, threads=1, no_curried_bodies=True,
                                   no_curried_metavars=True)
    save("stitch.lego", "".join(definition(a.name, a.arity, parse(a.body))
                                for a in result.abstractions))


if __name__ == "__main__":
    main()
