# Paired controls for construction-library compression

Both experiments use the project's fixed 80 training designs and two disjoint 80-design BrickNet holdouts. Each table row is a complete stream for one cohort in its saved order. Each arm starts independently and pays for its own definitions once per cohort. The decoder shares the graph schema, BrickNet catalogue and coding conventions. Every stream was decoded from packed bytes and checked against all 80 input graphs, including brick and contact order, endpoint identities, ports, colors, angle signs and rotation values.

## Incremental savings over field and record compression

| Cohort | A · ordinary (bits) | B · ordinary + construction library (bits) | Net bits saved | Reduction from A |
|---|---:|---:|---:|---:|
| Historical | 859,768 | 789,720 | 70,048 | 8.15% |
| Fresh | 924,909 | 854,985 | 69,924 | 7.56% |

A learns short reference codes for 64 part IDs, 16 colors and 493 exact yaw values from the training graphs. For each field it chooses the reference table that minimizes training length within the fixed-width reference / literal coding scheme, including the cost of sending the table. It groups contacts by unordered brick pair and encodes both brick indices once per group. A run or gap list restores contact positions, and direction flags restore endpoint order. Ports, contact types, flips and rotations are also encoded.

B uses the same tables and residual record format. It can additionally call any of the frozen 44 local construction rules, 11 spatial helpers and 8 composition functions under the original library's calling conventions. Local field arguments use the same dictionary coder as ordinary fields. The encoder can also send an ordinary graph body after a one-bit mode flag. An active call schedule pays for its identifiers, positions, arguments, helper selections and order information. Each stream pays 33,184 bits for its field dictionaries. A pays 3 bits for empty rule tables and B pays 9,363 bits for the complete construction library, including unused entries.

Calls reduced the graph bodies by 79,408 bits on historical and 79,284 bits on fresh, including all call overhead. In both cohorts all 80 bodies became shorter. Subtracting the extra 9,360 library bits yields the net figures above. Historical used 1,279 local and 32 composition calls. Fresh used 1,277 and 33 respectively. Local calls include local operands of composition calls. [Complete lengths, paired per-design body lengths and stream hashes](matched.json)

The experiment keeps the project's existing trained library and starts from the non-overlapping matches found by its original encoder. For each graph, the same deterministic search compares adding calls to an empty plan with dropping calls from the full plan. It measures each candidate with the new codec. Composition calls bundle any required local calls. The search admits the ordinary-only fallback. These measurements quantify this whole library under this coding scheme. They do not isolate any single named construction or establish an optimal encoding. The existing holdouts were previously evaluated and do not enforce unseen combinations.

## Re-scoring existing baseline rules

The reference is ordinary encoder A above. The numerator is the difference in complete stream lengths, including all eligible definitions once per 80-design cohort, calls, original ordering and residual records. Positive savings indicate shorter streams. No method was retrained or selected on either holdout.

| Frozen library added to A | Historical net bits | Historical reduction | Fresh net bits | Fresh reduction |
|---|---:|---:|---:|---:|
| Current construction and composition library | +70,048 | 8.15% | +69,924 | 7.56% |
| Stitch, construction rules | 0 | 0.00% | 0 | 0.00% |
| Local DreamCoder, construction rules spanning multiple records | 0 | 0.00% | 0 | 0.00% |
| Local DreamCoder, also admitting its single-contact template | +3,967 | 0.46% | +4,786 | 0.52% |
| SUBDUE, full 1,465-pattern library | −92,390 | −10.75% | −92,859 | −10.04% |
| SUBDUE, previously training-selected 377 patterns | −21,970 | −2.56% | −22,538 | −2.44% |

A construction call in the main comparison replaces multiple graph records describing at least two bricks together. SUBDUE's smallest motifs specify two brick records and a contact. Stitch's 13 frozen expressions specify literal fields. Local DreamCoder's two frozen functions specify a yaw value and a single contact between externally supplied brick IDs. Neither library contains a multi-record construction. With zero eligible rules their emitted streams reproduce A's SHA-256 hash on both cohorts. The default DreamCoder search produced no library. zlib has a separate final-storage comparison below.

The additional DreamCoder row admits its contact template and charges the expanded definition, including its yaw constant. The endpoints come from A's pair header. Each design chooses the cheapest of an ordinary body, a flag at every contact, or a gap-coded list of template calls. All choices and arguments are encoded. The template was used 1,018 / 1,136 times. This result shows what is gained by representing a particular kind of contact compactly.

For SUBDUE, each definition is itself an attributed graph and uses A's field and grouped-contact codes. For each graph, the encoder tries matching calls in native motif order and retains disjoint calls that reduce the complete body length. Call payloads encode the motif ordinal, brick positions and roles, and original contact slots. This greedy placement search is approximate. The full library saved 830 / 361 body bits from 57 / 27 calls, against an extra 93,220 definition bits per cohort. The smaller library saved 1,050 / 482 body bits against 23,020 extra definition bits. Both libraries were fixed before this evaluation. All baseline streams were decoded from packed bytes, with ordered records and floating-point bit patterns checked against the input. [Per-design measurements and stream hashes](frozen_baselines.json)

## Storage after zlib

| Cohort | zlib(primitive DSL), bytes | zlib(complete learned DSL), bytes | Extra bytes saved | Reduction from compressed primitive |
|---|---:|---:|---:|---:|
| Historical | 97,291 | 94,074 | 3,217 | 3.31% |
| Fresh | 106,308 | 102,365 | 3,943 | 3.71% |

This comparison uses the original project serializers and original call placements. The primitive streams reproduce 1,325,820 / 1,413,866 bits before packing. The learned streams reproduce 1,160,874 / 1,242,290 bits, including their 9,363-bit libraries. Each stream is packed most-significant bit first with final zero padding and compressed as a single fresh zlib 1.3.2 level-6 stream. Sizes include zlib framing. The learned rewrite improves final storage on both cohorts. The byte totals alone cannot attribute the difference to particular repeated structures or distinguish the effects of reordering the bytes. [Compressed lengths, stream hashes and readback counts](zlib_pair.json)

## Reproduce

Run from the project root with the project Python environment and the original archive at `data/bricknet/sft.npz.xz`. The upstream source supplies the catalogue and part geometry used in spatial calls. The benchmark only loads the data and geometry modules. The following commands use the source revision used in these runs.

```bash
mkdir -p .cache/upstream
git clone --filter=blob:none --no-checkout https://github.com/kulits/BrickNet.git .cache/upstream/bricknet
git -C .cache/upstream/bricknet sparse-checkout set src/bricknet
git -C .cache/upstream/bricknet checkout --detach 23ddd7b1b8759d4c0b20b2a920beef4f8129f82d
export BRICKNET_SOURCE="$PWD/.cache/upstream/bricknet"
export OPENBLAS_NUM_THREADS=1
python experiments/server_baselines/cohorts.py
python experiments/compression_controls/frozen.py
python experiments/compression_controls/matched.py
python experiments/compression_controls/zlib_pair.py
python experiments/compression_controls/frozen_baselines.py
```

The cohort and placement caches are local. The final three commands write the checked JSON results next to this document. The server used Python 3.10.20. The benchmark runs on CPU.
