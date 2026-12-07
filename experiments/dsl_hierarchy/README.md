# Nested and recursive LEGO construction libraries

The experiment freezes the previous DSL-bit library and its non-overlapping calls. Each uncaptured brick and each instantiated flat construction function becomes a unit. Candidates join adjacent, disjoint units through their actual BrickNet contacts. Held-out data use the same frozen definitions and their training order.

The first search learns binary joins over exact stud contact signatures (roles, ports, yaw). The second allows new joins to reference earlier joins. The third additionally offers a length-parameterized self-call with a one-unit base case, joining the last unit to the next unit during unwinding. A separate matched chain experiment compares fixed pairs, recursion only and both competing. This family can bind a common brick type once and pass the ports and/or yaw as arguments. Recursion is proposed in this bounded grammar; the learner selects the unit and contact pattern, and pays the definition cost. It does not synthesize arbitrary control flow.

Every selected production is encoded by child references and the full seam definition. The augmented stream stores construction-call counts, references, leaf anchor indices, edge positions, recursive repetition counts and any residual arguments. Applicable flat call payloads and remaining primitive records retain their original bit encoding. The decoder reads the learned definitions, expands the scheduled calls, and checks ordered nodes, edges, metadata and exact floating-point bits against every source model. Within each method the extended grammar expects its production count before graph data when the library is used. Unused libraries are still charged to a held-out split. Recursion-capable search requires support in at least two training models, at least two chain lengths and at least one length of three or more. New definitions are greedily selected by positive incremental net training savings, with a 32-definition budget. The flat segmentation is fixed; alternate segmentations are outside this experiment.

From the project directory in the BrickNet environment:

```sh
PYTHONPATH=scripts python experiments/dsl_hierarchy/prepare.py
PYTHONPATH=scripts python experiments/dsl_hierarchy/run.py
PYTHONPATH=scripts python experiments/dsl_hierarchy/chains.py
```

The first command creates two temporary caches. results.json contains the connected-join experiments; chain_results.json contains the matched fixed-pair and recursive-chain experiments. Levels count additional composition functions above the old library. In the chain experiment, repetition count measures true self-recursion separately from nested production depth.
