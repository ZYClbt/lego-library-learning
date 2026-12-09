# Do frozen construction rules transfer to new part combinations?

In 80 previously unused designs, a frozen rule wrote all contacts at **26/80 previously unseen part pairings (32.5%)**. In the same designs it covered **36/80 familiar pairings (45.0%)**. Each target was fixed before encoding. Both constituent part types appeared in training. Direct adjacency of the novel types, in either direction or with any contact kind, occurred in zero of the 80 training designs. The full library shortened this 80-design stream by **88,466 bits (11.33%)** relative to ordinary field and record compression. Whole-file savings include contacts elsewhere in the design.

[Presentation figure (PDF)](transfer.pdf) · [PNG](transfer.png) · [Frozen split and target brick IDs](split.json) · [Per-call evidence, byte hashes and graph costs](metrics.json) · [Summary and uncertainty](summary.json)

## Design and matched controls

The training, historical holdout and fresh holdout of the earlier benchmark were excluded from sampling, as were designs with identical part inventories. All bricks had to come from the training vocabulary. Designs had 60–120 bricks and at least 80% stud/hole contacts. Targets joined distinct part types, with an entire non-flipped, zero-rotation stud interface. Search for training adjacency used all contact kinds. Seeded hashing selected targets and paired designs without consulting any rule matches. This evaluates direct part-type combinations. New CAD families or structurally unrelated designs are a stronger generalization condition.

The strict contrast requires a familiar-control graph to have **no unseen distinct-type adjacency anywhere**. There were 957 eligible novel rows and only 18 familiar rows before inventory deduplication. The procedure paired 14 distinct designs per arm. Their mean sizes were 76.3 vs. 78.1 bricks and 197.4 vs. 177.7 contact records. A second, disjoint set of 80 designs each contributed one novel and one familiar target, matched on contact count where possible. Their graph sizes, component inventories and encoder plans are identical by construction. [Selection protocol](protocol.md)

| Comparison | Targets | Fully covered by core library | Fully covered including copies | Distinct type pairs represented | Bits added by removing target calls |
|---|---:|---:|---:|---:|---:|
| Strict novel designs | 14 | 1 | 3 (21.4%) | 14 | 127 |
| Strict familiar designs | 14 | 2 | 3 (21.4%) | 14 | 215 |
| Same 80 designs, novel targets | 80 | 19 | 26 (32.5%) | 77 | 1,936 |
| Same 80 designs, familiar targets | 80 | 27 | 36 (45.0%) | 77 | 1,827 |

All recorded hits covered the entire nominated interface. Among the 77 distinct novel type pairs in the within-design sample, 26 had a covered target. Of the 80 paired designs, 11 had only the novel target covered, 21 only the familiar target, 15 both and 33 neither. The paired difference was −12.5 percentage points (95% whole-design bootstrap interval −26.25 to +1.25, 20,000 draws). There is direct evidence of transfer; its relative frequency is imprecise. The strict 14-design arms are small. A single held-out design can also copy a pair seen elsewhere in that same design; the core-only column isolates use before adding that operation.

## Complete storage

The ordinary encoder sends training-fitted short codes and groups multiple contacts between the same two bricks. Each arm sends the same frozen 44 construction rules, 11 spatial helpers and 8 composition definitions in the core comparison. The complete encoder also admits the two frozen whole-design copy instructions and charges their decoder anew. The consecutive-port shorthand is excluded. Every complete design was decoded from packed bytes and compared to the ordered original, including float bit patterns. In a separate diagnostic all calls writing any target slots and their dependent composition calls were disabled. All 188 alternative bodies decoded exactly. A disabled call can also encode other contacts, so the removal costs describe complete affected calls.

| Graph stream | Ordinary bits | Core bits | Core + copies bits | Net vs. ordinary |
|---|---:|---:|---:|---:|
| Strict novel, 14 designs | 173,870 | 169,484 | 177,240 | −3,370 bits (−1.94%) |
| Strict familiar, 14 designs | 153,930 | 148,102 | 154,129 | −199 bits (−0.13%) |
| Same-design comparison, 80 designs | 781,122 | 712,764 | 692,656 | +88,466 bits (+11.33%) |

The same-design comparison has a single storage result because both targets come from the same encoded graph. In the 14-design arms, the core library paid for itself, but the copy extension's one-time overhead outweighed its body savings.

## Two real novel targets

- **Covered.** SFT row 45575, brick instances 7 and 66, uses part types 3666 and 99206. These types appeared individually in 28 and 2 training designs. Local construction rule 2 wrote both contact records (slots 20 and 86, port pairs 7→6 and 8→7). Removing the call added 74 bits.
- **Uncovered.** SFT row 56171, instances 28 and 29, joins 27925 and 60474. These appeared individually in 1 and 2 training designs. Both contact slots (23 and 134) remained ordinary residual records. No selected rule wrote either, and target-call removal changed the length by zero bits.

## Reproduce

Run from the repository root after the [frozen cohort setup](../compression_controls/README.md#reproduce). The split and analysis run on CPU.

```bash
export BRICKNET_SOURCE="$PWD/.cache/upstream/bricknet"
export OPENBLAS_NUM_THREADS=1
python experiments/novel_pairs/split.py
python experiments/novel_pairs/evaluate_transfer.py
python experiments/novel_pairs/report.py
```

On Slurm, the middle command can be queued with `sbatch experiments/novel_pairs/run.sbatch`.
