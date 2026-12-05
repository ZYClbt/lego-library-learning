# Inducing composition rules from recurring LEGO components

## Question and finding

Can a learner propose a common center joined to two parts of the same type without receiving that shape as a template? On the existing 80 larger BrickNet models, three of 156 automatically proposed functions encoded this relationship. All three survived a selector that allowed overlapping calls to compete before pruning library definitions. The original forward selector retained none. The three frozen functions made 67 calls in 39 of 80 additional SFT models.

## What the learner receives

The input is the 80 training graphs, rather than the 42 functions selected in the previous experiment. Enumerate every connected induced two-, three-, or four-node set whose internal edges are stud contacts without flip or rotation-vector fields. For each observed directed multigraph, align vertices across occurrences by considering all permutations. Preserve the number and direction of contacts on each edge. Use observed part-type equality patterns, labels and contact fields to break ties between alignments.

Use fixed signatures that recur in at least two training models as seeds. Fit a candidate to all seeds with the same topology and also to groups sharing the same partition of node types into equal values. Each fitted group must contain at least two different aligned part-type assignments. For each field, retain a constant if all observations agree, share a variable if two columns of the same kind agree across observations, and otherwise introduce separate variables. The output is an executable DSL function. This search can discover type identity at arbitrary nodes; it does not search arbitrary predicates, recursion or nested assemblies. No paired-rule implementation, named center, or target topology participates in proposing or scoring rules.

## Why the selector matters

The initial forward selector greedily chose the function with the largest net gain and permanently occupied the bricks used by its calls. It chose five two-brick functions and used none of the three paired candidates. After observing this result, we ran a second selector on the same candidates. It ranked all calls by individual byte savings, packed nonoverlapping calls, dropped functions that failed to pay for their definitions or lacked use in at least two models and two type assignments, and repacked until stable. Both selectors are greedy. The second experiment is exploratory; the held-out models did not participate in either fit.

| Training selector | Functions retained | Paired rules | Training net bytes saved | Held-out net bytes saved |
|---|---:|---:|---:|---:|
| Forward with irrevocable calls | 5 | 0 | 120,754 | 168,671 |
| Pack competing calls, then prune | 75 | 3 | 200,631 | 203,485 |

The latter library made 1,481 training calls and 1,506 held-out calls. Charging the complete library separately to each split, the held-out net saving was 203,485 bytes. Node handles, literal parameters, slot indices, and definitions are charged as UTF-8 text. Both rewrites reproduce every original graph field, dtype, shape and byte across 80 training and 80 held-out models.

## Post hoc probe

A function qualifies if it declares three bricks, draws the two outer part types from the same variable, allows an independent central type, and has equally many stud contacts with the same direction pattern on both arms. This probe is applied after induction. It tests a structural center; the data carry no builder-intent or temporal assembly labels.

| Rule | Contacts | Training calls | Held-out calls | Held-out models | Familiar type pairs never adjacent in training |
|---|---|---:|---:|---:|---:|
| r026 | Center supplies two stud contacts to each child | 25 | 23 | 16 | 7 |
| r038 | Center supplies one stud contact to each child | 31 | 22 | 17 | 14 |
| r046 | Each child supplies one stud contact to the center | 16 | 22 | 18 | 10 |

The three rules match 7, 63, and 51 distinct recurring fixed training signatures, respectively. For example, r038 has exactly one type argument for its two children. In training model 20840 the center is a 3001 brick (2×4) and both children are 6141 round plates (1×1). In model 20389 the center is a 3023b plate (1×2) and both children are 26604 bricks with studs on two adjacent sides. The child colors, contact ports, and angles in r038 can differ. The two-contact rule r026 additionally shares the two child-side port indices across arms, but none of the three requires the angles on both arms to agree. They therefore recover the broad relationship and differ from the earlier hand-specified interface constraint.

Held-out rows were sampled without using target motifs, with seed 966 from the remaining SFT rows meeting the 60–120 brick and 80% stud-contact filters. We excluded duplicate part inventories within the sample and any inventory in the training group. Of the type assignments actually used by the three rules on held-out models, 31 distinct ordered center–child pairs involved individually familiar types that had never been directly connected in either direction anywhere in the 80 training graphs. Similar design families may still occur across splits.

## Reproduction

From the project root with the existing local SFT archive and cohort manifest:

```bash
python scripts/induce_graph_rules.py
```

[Three generated functions](../results/induced_graph_rules/probe_candidates.lego) · [Full selected library](../results/induced_graph_rules/library.lego) · [Metrics, example nodes and held-out rows](../results/induced_graph_rules/summary.json)
