"""Select an SFT-only, size-matched cohort enriched for recurring fixed stud triples."""
import argparse
import ast
import csv
import io
import itertools
import json
import lzma
import os
from collections import Counter, defaultdict

import numpy as np

from bricknet_dsl import DATA, PILOT, encode
from evaluate_library import RESULTS
from learn_components import chars, choose, generalize, mine

OUT = "results/component_subset"
SEED = 966


def arrays(split):
    with lzma.open(os.path.join(DATA, split + ".npz.xz")) as src, np.load(io.BytesIO(src.read())) as z:
        return dict(z)


def get_graph(a, row):
    return {k: v[slice(*a["edge_ptr" if k.startswith("edge_") else "node_ptr"][row:row+2])]
            for k, v in a.items() if not k.endswith("_ptr")}


def triples(g):
    types = g["part_ids"].tolist()
    adj = [defaultdict(list) for _ in types]
    angles = (np.round(np.degrees(g["edge_yaw"]) % 360, 1) % 360 * 10).round().astype(int)
    usable = (g["edge_kind"] == 0) & ~g["edge_flip"] & ~(g["edge_rot"] != 0).any(axis=1)
    for (a, pa, b, pb), yaw, ok in zip(g["edge_idx"].tolist(), angles.tolist(), usable.tolist()):
        adj[a][b].append((0, pa, pb, yaw) if ok else ())
        adj[b][a].append((1, pb, pa, yaw) if ok else ())
    keys = set()
    for center, neighbors in enumerate(adj):
        arms = [(n, (types[n], tuple(sorted(ports)))) for n, ports in neighbors.items() if () not in ports]
        for (n, a), (m, b) in itertools.combinations(arms, 2):
            if m not in adj[n]:
                keys.add((types[center], *sorted((a, b))))
    return keys


def dump(name, data):
    with open(os.path.join(OUT, name), "w") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
        out.write("\n")


def lines_for(g, stems):
    return [ast.unparse(stmt) for stmt in ast.parse(encode(g, stems)).body]


def compare(a, rows, val, val_ids, stems, challenge):
    from evaluate_library import Template, opportunities
    from paired_rules import pack
    from learn_components import expand
    from bricknet_dsl import interpret
    groups, programs = defaultdict(list), {}
    for i in rows:
        programs[i] = lines_for(get_graph(a, i), stems)
        mine(i, programs[i], groups)
    keys = sorted(k for k, ms in groups.items() if len({m.model for m in ms}) >= 2)
    macros = [generalize(f"m{j:02}", k, groups[k]) for j,k in enumerate(keys)]
    selected, _, _ = choose(macros, programs)
    library = "".join(m.definition for m in macros if m.name in selected)
    defs = {fn.name:fn for fn in ast.parse(library).body}
    templates = [Template.parse(fn) for fn in defs.values()]
    triples_selected = {m.name for m,k in zip(macros, keys) if m.name in selected and len(k[0]) == 3}
    metrics = dict(recurrent_pairs=sum(len(k[0]) == 2 for k in keys),
                   recurrent_triples=sum(len(k[0]) == 3 for k in keys), library=len(selected),
                   triple_functions=len(triples_selected), definition_bytes=len(library.encode()))
    vocab = {s:i for i,s in enumerate(stems)}
    for name, archive, ids in (("train", a, rows), ("val", val, val_ids), ("matched_holdout", a, challenge)):
        before = after = covered = triple_used = 0
        for i in ids:
            graph = get_graph(archive, i)
            lines = lines_for(graph, stems)
            offers = opportunities(lines, templates)
            calls, occupied = pack(offers)
            rewritten = [c for _,c,_ in calls] + [line for j,line in enumerate(lines) if j not in occupied]
            built = interpret(expand(rewritten, defs), vocab)
            assert all((v.dtype,v.shape,v.tobytes()) == (built[k].dtype,built[k].shape,built[k].tobytes()) for k,v in graph.items())
            before += sum(map(chars,lines))
            after += sum(map(chars,rewritten))
            covered += bool(calls)
            triple_used += any(n in triples_selected for n,_,_ in calls)
        metrics[name] = dict(baseline=before, net=before-after-len(library.encode()),
                             covered=covered, triple_used=triple_used, verified=len(ids))
    return metrics, library


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency-only", action="store_true")
    frequency_only = parser.parse_args().frequency_only
    if frequency_only:
        OUT += "_frequency"
    os.makedirs(OUT, exist_ok=True)
    a = arrays("sft")
    with open(os.path.join(DATA, "part_names.json")) as src:
        stems = list(json.load(src))
    with open(os.path.join(PILOT, "models.jsonl")) as src:
        pilot = [json.loads(line)["sft_row"] for line in src]
    sizes = np.diff(a["node_ptr"])
    edges = np.diff(a["edge_ptr"])
    stud = np.diff(np.r_[0, np.cumsum(a["edge_kind"] <= 1)][a["edge_ptr"]])
    eligible = np.flatnonzero((sizes>=8) & (sizes<=30) & (edges>0) & (5*stud>=4*edges)).tolist()
    rng = np.random.default_rng(SEED)
    priority = {int(i):rank for rank,i in enumerate(rng.permutation(eligible))}
    by_key, inventories = defaultdict(list), {}
    for row in eligible:
        g = get_graph(a,row)
        inventories[row] = tuple(sorted(g["part_ids"].tolist()))
        for key in triples(g):
            by_key[key].append(row)
    ranked = sorted((k for k,rs in by_key.items() if len(rs)>=6), key=lambda k:(-len(by_key[k]),k))
    quotas = Counter(int(sizes[i]) for i in pilot)
    chosen, used_inv, targets, families = set(), set(), [], set()
    # Allocate at most eight fresh designs to each anchor. Different anchors use different part inventories.
    for key in ranked:
        family = tuple(sorted((key[0],key[1][0],key[2][0])))
        if family in families or (not frequency_only and len(set(family)) < 2):
            continue
        batch, local_inv, used_sizes = [], set(), Counter()
        for row in sorted(by_key[key],key=priority.get):
            size, inv = int(sizes[row]), inventories[row]
            if quotas[size] <= used_sizes[size] or inv in used_inv or inv in local_inv:
                continue
            batch.append(row)
            local_inv.add(inv)
            used_sizes[size] += 1
            if len(batch)==8:
                break
        if len(batch)<3:
            continue
        chosen.update(batch)
        used_inv.update(local_inv)
        quotas.subtract(used_sizes)
        families.add(family)
        targets.append(dict(signature=key, parts=[stems[key[0]], stems[key[1][0]], stems[key[2][0]]], assigned=batch,
                            eligible_sft_support=len(by_key[key])))
        if not sum(quotas.values()):
            break
    for row in sorted(eligible,key=priority.get):
        size,inv = int(sizes[row]),inventories[row]
        if quotas[size]>0 and inv not in used_inv:
            chosen.add(row)
            used_inv.add(inv)
            quotas[size]-=1
    rows = sorted(chosen)
    assert len(rows)==80 and Counter(sizes[rows])==Counter(sizes[pilot])
    dump("targets.json",targets)
    dump("sft_rows.json",rows)
    graph_dir=os.path.join(DATA,os.path.basename(OUT))
    os.makedirs(graph_dir,exist_ok=True)
    subset={}
    for key, values in a.items():
        if key.endswith("_ptr"):
            subset[key]=np.r_[0,np.cumsum(np.diff(values)[rows])]
        else:
            offsets=a["edge_ptr" if key.startswith("edge_") else "node_ptr"]
            subset[key]=np.concatenate([values[offsets[r]:offsets[r+1]] for r in rows])
    np.savez_compressed(os.path.join(graph_dir,"graphs.npz"),**subset)
    ids = set(rows)
    with lzma.open(os.path.join(DATA,"captions_sft.jsonl.xz"),"rt") as src, open(os.path.join(OUT,"manifest.csv"),"w") as out:
        writer=csv.writer(out,lineterminator="\n")
        writer.writerow(["sft_row","source_id","parts","contacts","target_group"])
        for j,line in enumerate(src):
            row, caption = divmod(j,5)
            if not caption and row in ids:
                writer.writerow([row,json.loads(line)["id"],sizes[row],edges[row],
                                 next((t for t,v in enumerate(targets) if row in v["assigned"]), "")])
    with open(os.path.join(RESULTS,"models.csv")) as src:
        val_ids=[int(r["val_row"]) for r in csv.DictReader(src)]
    val=arrays("val")
    metrics=dict(sft_total=len(sizes), eligible=len(eligible), distinct=len(by_key),
                 support_ge_2=sum(len(v)>=2 for v in by_key.values()), support_ge_6=len(ranked))
    # A conditional test asks whether a learned component can be recognized when present.
    # Exclude training inventories from both cohorts and keep each test inventory unique.
    challenge, assignments = [], []
    blocked = used_inv | {inventories[i] for i in pilot}
    for group, target in enumerate(targets):
        for r in sorted(by_key[target["signature"]],key=priority.get):
            if inventories[r] in blocked:
                continue
            challenge.append(r)
            assignments.append(group)
            blocked.add(inventories[r])
            if assignments.count(group)==5:
                break
    dump("matched_holdout.json", [dict(sft_row=r,target_group=g) for r,g in zip(challenge,assignments)])
    for label, cohort in (("pilot",pilot),("enriched",rows)):
        metrics[label], library=compare(a,cohort,val,val_ids,stems,challenge)
        with open(os.path.join(OUT,label+".lego"),"w") as out:
            out.write(library)
    dump("metrics.json",metrics)
    print(metrics,flush=True)


if __name__=="__main__":
    main()
