"""Select the pilot and count port-aware stud motifs. Run from the project root."""
import io
import itertools
import json
import lzma
import os
from collections import defaultdict

import numpy as np

DATA = "data/bricknet"
PILOT = os.path.join(DATA, "pilot")
SEED = 966
os.makedirs(PILOT, exist_ok=True)
with open(os.path.join(DATA, "part_names.json")) as source:
    catalog = json.load(source)
part_stems = list(catalog)
with lzma.open(os.path.join(DATA, "sft.npz.xz")) as source:
    with np.load(io.BytesIO(source.read()), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}

# (G + 1,) int64 offsets into the part and edge arrays of G assemblies.
nodes, edges = arrays["node_ptr"], arrays["edge_ptr"]
# (E + 1,) int64 cumulative count of stud-family contacts; zero-edge graphs are excluded.
is_stud = np.isin(arrays["edge_kind"], [0, 1])
prefix = np.r_[0, np.cumsum(is_stud, dtype=np.int64)]
stud_counts = np.diff(prefix[edges])
sizes, contacts = np.diff(nodes), np.diff(edges)
eligible = np.flatnonzero((sizes >= 8) & (sizes <= 30) & (contacts > 0) & (5 * stud_counts >= 4 * contacts))
chosen = np.sort(np.random.default_rng(SEED).choice(eligible, 80, replace=False))
selected = set(chosen.tolist())
captions = defaultdict(list)
with lzma.open(os.path.join(DATA, "captions_sft.jsonl.xz"), "rt") as source:
    for line_index, line in enumerate(source):
        row = line_index // 5
        if row in selected:
            captions[row].append(json.loads(line))
assert line_index + 1 == 5 * len(sizes)
subset = {}
for name, values in arrays.items():
    if name in ("edge_ptr", "node_ptr"):
        subset[name] = np.r_[0, np.cumsum(np.diff(values)[chosen])]
    else:
        offsets = edges if name.startswith("edge_") else nodes
        subset[name] = np.concatenate([values[offsets[i]:offsets[i+1]] for i in chosen])
np.savez_compressed(os.path.join(PILOT, "graphs.npz"), **subset)

# Keys encode the center and its arms, including every contact between each pair.
# Arm labels retain stud/hole direction and both local port indices. Colors are ignored.
def child_interface(arm: tuple) -> tuple:
    stem, ports = arm
    return stem, tuple(sorted((side, child, yaw) for side, _, child, yaw in ports))


matches = defaultdict(lambda: defaultdict(set))
paired_placements = defaultdict(list)
with open(os.path.join(PILOT, "models.jsonl"), "w") as manifest:
    for pilot_row, i in enumerate(chosen.tolist()):
        records = captions[i]
        assert len(records) == 5 and len({r["id"] for r in records}) == 1
        entry = dict(pilot_row=pilot_row, sft_row=i, source_id=records[0]["id"], parts=int(sizes[i]),
                     edges=int(contacts[i]), stud_edges=int(stud_counts[i]), captions=[r["caption"] for r in records])
        manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
        stems = [part_stems[p] for p in arrays["part_ids"][nodes[i]:nodes[i+1]]]
        neighbors = defaultdict(lambda: defaultdict(list))
        for j in range(edges[i], edges[i+1]):
            a, ac, b, bc = map(int, arrays["edge_idx"][j])
            yaw = round(float(np.degrees(arrays["edge_yaw"][j])) % 360, 1) % 360 if is_stud[j] else None
            neighbors[a][b].append((0, ac, bc, yaw))
            neighbors[b][a].append((1, bc, ac, yaw))
        for center, adjacent in neighbors.items():
            arms = {b: (stems[b], tuple(sorted(ports))) for b, ports in adjacent.items()
                    if all(port[3] is not None for port in ports)}
            for b, arm in arms.items():
                if center >= b:
                    continue
                reverse = (stems[center], tuple(sorted(neighbors[b][center])))
                key = min((stems[center], arm), (stems[b], reverse))
                matches[key][i].add((center, b))
            for a, b in itertools.combinations(arms, 2):
                if b in neighbors[a]:
                    continue
                key = (stems[center], *sorted((arms[a], arms[b])))
                matches[key][i].add((center, min(a,b), max(a,b)))
                # Let the anchor type and its occupied ports vary across builds.
                # Both copies must present exactly the same interfaces and yaw.
                if child_interface(arms[a]) == child_interface(arms[b]):
                    paired_placements[i].append([center, a, b])

with open(os.path.join(PILOT, "motifs.jsonl"), "w") as result:
    for key, by_model in sorted(matches.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(by_model) < 2:
            continue
        stems = [key[0]] + [arm[0] for arm in key[1:]]
        record = dict(parts=[catalog[s] for s in stems], signature=key, models=len(by_model),
                      occurrences=sum(map(len, by_model.values())), instances={i: sorted(v) for i,v in by_model.items()})
        result.write(json.dumps(record) + "\n")
print(f"{len(sizes)} graphs, {len(eligible)} eligible, {len(selected)} selected")
with open(os.path.join(PILOT, "paired_placements.json"), "w") as output:
    json.dump(paired_placements, output, indent=2)
