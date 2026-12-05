# Rotation-aware sharing in L3_054

![Original children, aligned children, and shared core](../results/rotation_core/alignment.png)

The first two panels show the frozen eight-brick children in the parent's coordinate frame. The next two show the same view after alignment. Green identifies the seven corresponding bricks, with the residual tile or grille highlighted. Panels are fitted individually and colors denote component membership.

## Alignment and exact decoding

On training row 9076 we searched the 24 proper axis-aligned rotations and translations anchored at same-type brick centers. Matching required agreement of both transformed mesh vertex sets within 0.001 LDraw units. In the coordinate frame of the first g02 brick, a 180-degree turn around Y with zero translation aligns seven bricks and their seven internal contacts. Seven is the maximum possible by part type. The remaining 3069b tile and 2412b grille each have one contact to the core.

The geometric match also passes on training rows 34127 and 58653 and supplementary SFT rows 39767 and 53692. Maximum deviation across mesh vertices and internal connector origins is 0.000025 LDraw units. The two sides use different local frames on several bricks. Recovering the stored graph requires a node permutation, color bindings and 15 port-index or yaw field corrections in addition to the residuals. The executable supports these two orientations. Its rotation flag selects the corresponding local-frame corrections.

Substituting the two wrappers in the frozen library leaves all parent calls unchanged. On all five rows the complete 42-brick call emitted the original primitive statements in order. Restoring those statements to their original slots reproduced every array of the full host graph byte for byte. The two supplementary rows resemble training designs. There were no occurrences in the original random held-out cohort.

## Cost

| Encoding of both children | Independent definitions | Shared core | Bytes saved |
|---|---:|---:|---:|
| Original executable DSL vs. new executable | 1,647 | 1,896 | −249 |
| Same table format, including stand-alone executable helpers and wrappers | 1,210 | 1,896 | −686 |
| Compact table data only, including orientation choices | 643 | 660 | −17 |

These are UTF-8 byte counts. Definitions are charged once. The shared representation includes both residual bricks and their contacts, node order, color bindings, and the port/yaw corrections. The first two rows include executable text. The last row isolates stored data assuming the corresponding decoder is available. The counts characterize these encodings, not the minimum attainable cost.

## Earlier deduplication

During iterative construction, group candidates by their complete training footprint (source row and sorted primitive brick indices for every occurrence). For an already admitted footprint, skip code generation and scoring. For new footprints, stream each candidate's definition length and compare its original incremental cost before assembling the winning source. The third layer still scores 65 topologies but materializes just five definitions. The fourth layer admits zero of four candidates. Running the full pipeline reproduced the frozen library and metrics files byte for byte. Equivalent training footprints do not imply equivalence on arbitrary future designs.

## Reproduction

From the project root with the existing graph inputs, mesh catalog and BrickNet renderer dependencies:

```bash
python scripts/rotated_core.py /path/to/extracted/glb
python scripts/iterative_components.py
```

[Exact measurements and correspondence](../results/rotation_core/summary.json) · [Independent table program](../results/rotation_core/direct_table.lego) · [Shared-core program](../results/rotation_core/shared_core.lego)
