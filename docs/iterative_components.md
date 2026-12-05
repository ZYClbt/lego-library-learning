# Iterating the LEGO component library

Using the same 80 larger BrickNet training models, start with the frozen 42 first-layer functions. In each round enumerate connected groups of two or three disjoint callable instances joined by stud contacts. At least one child must have been added in the preceding round; the others may come from any earlier round. Fit the connector fields on training occurrences. Require evidence from at least two model rows. Keep the existing second layer unchanged.

From the third layer onward, group candidates by the complete set of training placements (model row and set of brick nodes). Keep one representative per previously unseen placement set. Among equivalent candidates prefer the largest stand-alone training byte saving relative to their immediate expansion, breaking ties by shorter definition and then name. Equivalence here is empirical; another decomposition of the same training placements could behave differently outside training. Stop when the next round adds no representative. This is an iteration of the learning algorithm. Its output functions form an acyclic call graph.

| Layer | Recurrent candidate definitions | New representatives | Training rows / occurrences | Original held-out rows / occurrences | Supplementary SFT rows / occurrences |
|---|---:|---:|---:|---:|---:|
| 2 | 17 | 17 | 7 / 47 | 0 / 0 | 4 / 28 |
| 3 | 65 | 5 | 3 / 15 | 0 / 0 | 2 / 10 |
| 4 | 4 | 0 | — | — | — |

All five third-layer functions occur in training rows 9076, 34127 and 58653. They match supplementary rows 39767 and 53692. The fixed random held-out set contains 80 rows and had no callable first-layer components. The 7,148-row supplementary cohort uses the earlier exhaustive second-layer results as a necessary row filter: every higher-layer match contains a second-layer match. The two learned layers yield 62 training calls and 38 supplementary calls. Each of those 100 calls was expanded individually, restored to the original primitive slots, and checked byte-for-byte against every full graph array. Occurrences can overlap.

## A 42-brick call

```text
L3_054 (42)
├── g673 (8)
├── h007 (20)
│   ├── g02 (16)
│   └── g660 (4)
└── h010 (14)
    ├── g1061 (8)
    └── g651 (6)
```

The accounting compares calling each new function with explicitly calling its immediate children and writing the cross-component connections. Both use the same outer primitive-slot schedule. Charge the new definition once and use nonoverlapping positive-saving occurrences of that function on training models. Under this measure L3_054 saves 1,024 bytes over three calls. These are per-function savings, not a jointly optimized saving over the best complete previous-layer library.

[Executable layers](../results/iterative_components/library.lego) · [Per-layer metrics, source rows and witnesses](../results/iterative_components/metrics.json)

Run from the project root after preparing the larger cohort and its second-layer witnesses:

```bash
python scripts/iterative_components.py
```

## Visualizing L3_054

![Five first-layer children assembled into L3_054](../results/iterative_components/L3_054_layers.png)

![Three training and two additional SFT placements](../results/iterative_components/L3_054_models.png)

The assembly figure uses training row 9076. Colors consistently identify the five first-layer functions. The vertical purple line represents a direct call to g673. The arrows show function composition; each panel is fitted independently. In the five-model figure, the top row uses the recorded BrickNet color codes and official LDraw base RGB values. The lower row makes the rest of the build translucent and draws the 42 matched bricks in component colors. Both figures use decoded part poses and official meshes. All five placements were checked against the exact parts, colors, and internal contacts produced by the frozen function.

With the poses aligned on the same g02 brick and transform entries rounded to three decimals, rows 34127 and 39767 share all 70 part-type/pose pairs; adding color distinguishes 13 of them. Rows 58653 and 53692 share 59 of 60 part-type/pose pairs. The remaining brick has the same type (98138) at a different position. This limits what the two supplementary matches show about transfer across design families.

To render the two figures, supply the official GLB directory and [LDraw color table](https://library.ldraw.org/library/official/LDConfig.ldr):

```bash
python scripts/render_iterative_example.py /path/to/extracted/glb /path/to/LDConfig.ldr
```
