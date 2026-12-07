import ast
from functools import lru_cache
import numpy as np
from bricknet import load_catalog
from bricknet.graph import _part_info

@lru_cache(None)
def layout(name):
    fn = next(f for f in tree.body if f.name == name)
    params = [a.arg for a in fn.args.args]
    types, groups = {}, {}
    for stmt in fn.body:
        f = stmt.value
        if f.func.id == "part":
            types[f.args[0].id] = f.args[1]
        else:
            for end in (0, 1):
                node, port = f.args[2*end:2*end+2]
                key = 2*int(node.id[1:])+end
                groups.setdefault(key, []).append((types[node.id], port))
    return params, groups

@lru_cache(None)
def grid(stem, end):
    info = _part_info(load_catalog().id_to_stem.index(stem))
    return {i: tuple(info.frames[i,:3,3]) for i,c in enumerate(info.conns)
            if c[1] == ("stud", "hole")[end]}

@lru_cache(None)
def ports(stem, end, pattern):
    points = grid(stem, end)
    xyz = np.array(list(points.values()))
    if not len(xyz): raise ValueError("no ports")
    half = np.ptp(xyz, axis=0)/2
    slope, intercept, offsets = pattern
    center = xyz.min(axis=0) + half + half*slope + intercept
    result = []
    for offset in offsets:
        hits = [p for p,v in points.items() if np.max(abs(v-(center+offset))) < 1e-5]
        if len(hits)!=1: raise ValueError("unresolved port")
        result.append(hits[0])
    return tuple(result)

def S(number, choices, *values):
    name = f"r{number:03}"
    params, groups = layout(name)
    omitted = {port.id for k in choices for _,port in groups[k] if isinstance(port,ast.Name)}
    args = dict(zip((p for p in params if p not in omitted), values, strict=True))
    def value(expr):
        return args[expr.id] if isinstance(expr,ast.Name) else expr.value
    for k,i in choices.items():
        group = groups[k]
        ids = functions[i](value(group[0][0]),k%2)
        for (_,port),p in zip(group,ids):
            if isinstance(port,ast.Name): args.setdefault(port.id,p)
            if value(port)!=p: raise ValueError("inconsistent port")
    return name, [args[p] for p in params]
