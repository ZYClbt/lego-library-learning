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
