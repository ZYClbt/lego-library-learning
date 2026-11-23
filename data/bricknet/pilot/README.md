# BrickNet SFT pilot

Seed 966 selects 80 distinct SFT rows uniformly without replacement from 19,831 eligible assemblies. Eligible rows have 8–30 parts, at least one connection, and at least 80% stud-family contacts by edge count. Several contacts can join the same two bricks. This sample has 1,495 parts and 3,818 contacts. All contacts are stud-family in 39 assemblies.

- `graphs.npz` preserves the source graph fields and local indices; offsets are rebased to pilot order.
- `models.jsonl` maps each pilot row to its original SFT row, source ID, counts, and all five captions.
- `motifs.jsonl` lists recurring port-specific patterns with counts and graph-local instance IDs keyed by SFT row. Pairs retain all contacts; triples are induced open paths with two stud-only arms. Colors are ignored and canonical-edge yaw is rounded to 0.1 degrees. Part types and both port indices must match. No part-symmetry normalization is applied.
- `paired_placements.json` maps each qualifying SFT row to triples of local part indices in the order anchor, copy A, copy B. The two copies have the same part type, child-side ports, contact directions and contact yaw. Anchor type and anchor ports can vary across examples. Instances may overlap.

## Initial observations

| Candidate | Distinct models | Occurrences | Interpretation |
|---|---:|---:|---|
| Aligned pair of 1×2 plates | 6 | 8 | Two matching stud contacts and the same orientation. |
| Two 1×2 door-rail plates on a 2×6 plate | 2 | 2 | Same ports in SFT rows 20557 and 27377, captioned as a backbone and train chassis. |
| Two copies attached to one anchor | 65 | 391 | Parameterized placement candidate. A group of four copies can yield six pairs. The count alone establishes neither reflection symmetry nor compression. |

In total, 23 port-specific two-part signatures and one open three-part signature occur in at least two distinct model rows. Captions were used for interpretation only. This is exploratory evidence from the sampled rows; transfer and net description-length savings require a held-out evaluation.

From the project root, reproduce with `python scripts/bricknet_pilot.py` using NumPy, the two original SFT archives and the v1 part-name vocabulary in `data/bricknet/`. [Official schema](https://github.com/kulits/BrickNet/blob/master/DATA.md) · [Part vocabulary](https://github.com/kulits/BrickNet/blob/master/src/bricknet/_data/v1/part_names.json)

## Primitive construction programs

Run `python scripts/bricknet_dsl.py` from the project root after generating the pilot. It writes one plain-text program per SFT row to `programs/sft_<row>.lego`, reads each file through a literal-call interpreter, and saves the verified graph batch to `reconstructed.npz`. The 80 programs reproduce all nine arrays, including their dtypes, shapes, node and contact order, and binary64 joint parameters.

`part(handle, stem, color=...)` declares a brick using the BrickNet catalog stem and original color code. `connect(a, port_a, b, port_b, kind, ...)` records one oriented connector contact; several statements may reference the same two bricks. Optional yaw, flip and rotation arguments default to positive zero, false and a zero vector. The arguments preserve BrickNet's raw joint semantics, including the slide value in the yaw field for axle contacts. The statements describe the finished graph. Their order is not a human assembly trace.

In row 20557, p2 is the 2×6 plate and p4 and p5 are the door rails. In row 27377, p5 is the plate and p2 and p7 are the rails. The pilot matcher rounded angles when proposing this motif; the interpreter retains the original values.

## First learned library

After generating the primitive programs, run `python scripts/learn_components.py`. Rewritten programs and `library.lego` are saved under `library/`. The learner enumerates stud-connected pairs and open triples, canonicalizes the node roles and counts support across distinct models. Matching rounds contact yaw to 0.1 degrees. Function arguments retain the exact original floats. An argument constant across matches becomes a literal; varying arguments with identical columns share a parameter.

Selection greedily maximizes net UTF-8 source bytes saved, requiring uses in two distinct models and disallowing overlapping primitive statements. Both alternatives use the same primitive formatter with one statement per line. The score charges for definition text, calls, all arguments and statement-position metadata. This text cost depends on the serialization. It measures in-sample compression, and the greedy search does not guarantee the globally smallest library.

On the 80-model pilot, 13 of 24 candidates were retained, accounting for 42 calls. Primitive programs used 252,290 bytes; rewritten programs used 247,028 bytes plus 2,942 bytes of definitions. All model slices matched the source NPZ by shape, dtype and bytes, including node and contact order. The three-part door-rail function m16 saved 107 bytes across SFT rows 20557 and 27377 after paying its 314-byte definition cost. The slots keyword carries the original zero-based primitive statement positions for lossless expansion; it is handled by the DSL interpreter.
