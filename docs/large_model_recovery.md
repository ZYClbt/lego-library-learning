# Shared components in 80 larger BrickNet models

The cohort contains 80 SFT designs with 60–100 bricks (median 76), enriched for selected recurring three-brick motifs. A component is a connected induced graph containing at least two part types. The signature includes each part type and every internal stud contact, including both port indices, direction, and yaw rounded to 0.1°. Colors may vary. Support counts distinct model rows. Neither physical occurrence count nor the number of independent design families is measured by this statistic.

## How much structure exists?

| Bricks | Distinct recurrent signatures | Models with any such signature | Signatures supported by at least 4 models |
|---:|---:|---:|---:|
| 2 | 364 | 80 | 39 |
| 3 | 509 | 73 | 16 |
| 4 | 1,308 | 41 | 3 |
| 5 | 4,181 | 25 | 0 |
| 6 | 14,144 | 9 | 0 |

These sizes were exhaustively enumerated. Extending a connected motif one adjacent node at a time, retaining only signatures present in at least two models, preserves every recurrent connected motif. A separate bounded search by ordered breadth-first prefixes found another 761 signatures of sizes 7–16, including 70 of size 16. In the proposal trace, all 70 sixteen-brick candidates come from just five model rows: 47 from the same three-row group, nine from a pair within that group, and 14 from a different pair. The search can miss additional occurrences. This gives a lower bound of 21,267 signatures from 2–16 bricks. Many signatures overlap. Although 14,144 six-brick motifs recur across models, each is supported by only two or three models, so this count is a poor proxy for the size of a useful library.

## Which structures do the learners recover?

All fits use the same 80 larger training graphs. A recovered fixed signature must be expressed by a single call covering all its parts and internal contacts, and the chosen rewrite must use that signature in at least two models. For a parameterized rule, one definition can cover several concrete signatures. Net savings are UTF-8 bytes after charging definitions, arguments, and ordering metadata under each method's encoding.

| Method | Functions | Distinct recovered mixed-part signatures | Models using a call | Training net bytes saved |
|---|---:|---|---:|---:|
| Fixed two/three-brick templates | 113 | 63 pairs, 31 triples | 80 | 55,544 |
| Paired-placement rules alone | 9 | 18 triples | 80 | 63,364 |
| Fixed + paired | 122 | 48 pairs, 32 triples | 80 | 101,124 |
| Ordered Stitch | 13 | 0. Four yaw, seven color, one rotation and one flip abbreviation | 80 | 132,962 (field-substitution scorer) |
| DreamCoder, local proposals | No final library | Two yaw candidates reached scoring | — | — |
| SUBDUE | 13 | 0 mixed-part signatures. All definitions use one part type each | 11 | 4,106 |
| Graph prefixes + existing function selector | 42 | 25 triples, 2 four-brick, 3 five-brick, 4 six-brick, 1 seven-brick, 5 eight-brick, 2 sixteen-brick | 67 | 22,453 |

SUBDUE used the upstream beam of four, at most four contact edges, and the top 13 patterns. The fixed learner only proposes pairs and open triples. The paired skeleton is specified in advance; parameters and retention are fitted on these graphs. The paired variants were selected alongside the fixed library and then evaluated alone and jointly. Calls compete for overlapping primitive statements. Adding rules can displace fixed calls. Each graph-method rewrite was verified against all original graph arrays for all 80 models.

Ordered Stitch completed training in 669 seconds. The subsequent upstream rewrite raised an internal utility-bound assertion. We used the frozen 13 closed field expressions with an exact substitution pass that preserves keyword argument order; expansion reproduced the DSL text and original graph arrays for 80/80 models. The net byte figure uses this independent scorer. DreamCoder typed the 80 programs with 2,182 primitives and proposed two angle fragments in its first round. The 600-second induction budget expired during scoring, before producing a final library. The local proposer operates within individual statements.

## Can a large component become an executable function?

The last row feeds the 1,328 recurrent mixed-type breadth-first candidates of sizes 3–16 into the existing definition-and-call cost selector. It retains one witnessed instance per candidate per model during proposal. The same color/yaw parameter fitting, definition charges, and greedy nonoverlap criterion used by the fixed learner select 42 functions, of which 17 have at least four bricks. This is a one-level library. The restricted proposal and overlap policy affect achievable net savings.

| 16-brick function | Part types | Internal contacts | Training models using it | Net bytes from those calls | Additional model rows with exact graph signature |
|---|---:|---:|---|---:|---|
| g02 | 4 | 57 | 9076, 34127, 58653 | 5,425 | 39767, 53692 |
| g788 | 6 | 31 | 21606, 31303 | 1,566 | 3000, 9842 |

Both functions come from the same model groups as the two sixteen-brick gallery examples. They select different subgraphs. The extra matches come from scanning all 7,228 other SFT models meeting the original size and stud-share filters. The scan tests shape and connection identity; it does not evaluate color restrictions, call cost, or generalization across independent design families.

## Reproduction

Use the existing project environment. Run from the project root after preparing the cohort with `scripts/cohort_gallery.py`. The SUBDUE and DreamCoder upstream revisions match the [pilot comparison](method_comparison_zh.md).

```bash
python scripts/large_structure_methods.py exact
python scripts/large_structure_methods.py fixed-paired
python scripts/large_structure_methods.py graph-prefix
python scripts/large_structure_methods.py transfer
PYTHONHASHSEED=0 python scripts/large_structure_methods.py subdue --upstream /path/to/Subdue/src
python scripts/stitch_ordered.py --train-graphs data/bricknet/component_subset_large/graphs.npz --output results/large_methods/stitch
python scripts/score_literal_stitch.py
PYTHONHASHSEED=0 python scripts/dreamcoder_frontiers.py /path/to/ec --local-candidates --train-graphs data/bricknet/component_subset_large/graphs.npz --seconds 600 --output results/large_methods/dreamcoder
```

[Exact counts and model support](../results/large_methods/exact_counts.json) · [Executable graph-prefix functions](../results/large_methods/graph_prefix.lego) · [Model and node witnesses](../results/large_methods/large_functions.json)
