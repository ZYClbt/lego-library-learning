# Measuring LEGO construction libraries in DSL bits

The unit is one bit in a concatenated, decodable stream. The decoder, BrickNet part catalog, graph field ordering and primitive operator semantics are common to all methods. No white space, Python spelling or comments are charged. This is one explicit coding convention, not a universal description length.

## Encoding

- The library gives its rule and helper counts (Elias gamma coding of each nonnegative count plus one). Each construction definition includes its 8-bit ID, part and edge counts, topology, and tagged fields. Fields are typed literals or numbered variables. Repeated variables impose equality. Spatial definitions carry a 5-bit ID, shape length, elastic/fixed mode, slopes, intercepts and offsets. Signed integer coefficients have a short signed gamma representation; non-integral coefficients retain binary64 precision.
- Graphs begin with node and edge counts. The stream scans uncovered node slots in order. A one-bit tag distinguishes a primitive part from a call. Primitive parts contain a catalog index and a gamma-coded color. Raw edges contain both node references, port indices, connector kind, yaw, flip and rotation. Reference widths depend on the graph size. Positive and negative zero have distinct encodings; nonzero binary64 angles are kept exactly.
- A call pays for its rule ID, node-role ordering, remaining node positions, original edge positions, and arguments that cannot be reconstructed from the definition. A flag indicates optional spatial calls. If present there is a one-bit count selector (one or two); each selection pays for an eligible role and a 5-bit helper reference. Its predicted ports can then be omitted. No end-specific token is built in.
- All reported net lengths include the entire frozen library once per split. Stream lengths exclude optional final byte padding. Decoding verifies each primitive graph record in order, including the bit patterns of floating-point fields. The original graph schema fixes the output array dtypes.
- The same 80 larger training and 80 larger held-out designs are used. Candidate construction definitions are generated from train only. The spatial pool includes previous train-generated definitions plus additional training candidates ranked by potential saved port bits less definition length. Up to two spatial roles can be selected per construction call. Two training initializations and greedy overlap packing are used, so library selection is approximate.
- The old-library control uses the previously frozen Python-scored library with all its calls repacked and costed under the new code. The pair ablation forbids the specific r046/base-hole role plus the diagnosed opposite-end function. That function may still serve other construction rules. The fixed-library ablation forbids the same pairing at evaluation while retaining all library costs. Other rules can still describe the same physical bricks.

## Reproduction

Run from the LEGO project directory with the BrickNet environment active:

```sh
clang++ -O3 -std=c++17 experiments/dsl_bits/selector.cpp -o /tmp/lego_dsl_bits
LEGO_SELECTOR=/tmp/lego_dsl_bits PYTHONPATH=scripts python experiments/dsl_bits/run.py
```

## Held-out ablations

audit.py examines every selected spatial role. A semantic match requires a learned equal-child-type constraint, contacts with two distinct children on disjoint sides, actual contacts at the two outermost coordinates on a longest lateral axis, and a predictor with opposing extent coefficients at those contacts. It forbids all such encoded calls and repacks with the same library. The two roles in a single larger construction can both qualify. A separate ablation removes the shared opposite-end helper for all possible uses, deducts its definition cost and repacks.

text_control.py repeats training under Python byte cost on the exact same 156 construction and 26 spatial candidates, using the same two initializations, overlap policy and maximum of two spatial roles per call. Its DSL rescore freezes the text-selected definitions and chooses call placements using DSL bit costs.

```sh
PYTHONPATH=scripts python experiments/dsl_bits/audit.py
clang++ -O3 -std=c++17 experiments/elastic_spatial/warm.cpp -o /tmp/lego_text_select
TEXT_SELECTOR=/tmp/lego_text_select PYTHONPATH=scripts python experiments/dsl_bits/text_control.py
```
