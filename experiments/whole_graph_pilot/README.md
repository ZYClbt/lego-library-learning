# Whole-design language model pilot

Can a language model identify recurring construction patterns directly in complete LEGO graphs that help the existing construction library encode new designs?

## What the model saw

The proposing model was the Codex assistant in the ongoing project conversation. It saw the first three graphs in the frozen training order, rows 6, 1060 and 1740, containing 66, 61 and 82 bricks and 156, 70 and 242 contacts. Each graph contained every brick label, color, ordered contact, endpoint port, connector type, yaw, flip and rotation. The representation uses port identities and supplies no absolute pose or rendering. The prompt requested up to three rules and two named witnesses per rule. No graph was pre-segmented, and the prompt supplied no examples of rules. The conversation did contain previous project results and examples, so this pilot measures assisted proposal in context. There was one proposal pass. It used no external model API.

The prompt generator and candidate specifications were committed at `90296db` before testing any of their matches. All six cited training witnesses passed. On row 6, changing the color of a copied brick, introducing a gap in a contact run, and changing a port in the copied path respectively invalidated the three witnesses. [Complete input](prompt.txt) · [Frozen model proposals and witness IDs](proposals.json)

## Recurrence

A match requires corresponding brick types, colors, ports and exact contact attributes wherever the copy instruction infers them. Copies occur at disjoint brick IDs within one design. Extra external connections are allowed. For the run rule, a single pair of bricks uses at least two contacts, port numbers increase by one on both sides, and yaw is identical throughout. The rule concerns port numbering and does not imply a straight physical line.

| Candidate | Other 77 training designs | Historical 80 | Fresh 80 |
|---|---:|---:|---:|
| Copy a connected pair, including its contact interface | 77 | 79 | 78 |
| Encode a run of consecutive port numbers | 74 | 76 | 79 |
| Copy a directed three-brick path and both interfaces | 56 | 62 | 53 |

For example, fresh row 24942 contains paths 1 → 33 → 5 and 2 → 34 → 8. Both use parts 24299 → 67329 → 15068 with colors 4 → 29 → 4. In both paths the two contacts join port 4 to 10 and port 14 to 4. This illustrates a matching subassembly found outside the graphs shown to the model.

## Incremental compression

The comparator is the project's existing ordinary coding **plus** frozen construction and composition library. The evaluator reproduced every historical and fresh per-design baseline length. It kept the original graph plans, then tried encoding remaining records with the three proposals. It used a deterministic greedy search over calls and compared the selected plan with the original encoding per graph. A copy can refer to an already reconstructed occurrence in the same graph. Uncovered records still use the original codec.

| Cohort | Existing library, bits | With all three rules, bits | Net savings | Reduction |
|---|---:|---:|---:|---:|
| Training, 80 | 646,914 | 626,316 | 20,598 | 3.18% |
| Historical, 80 | 789,720 | 744,068 | 45,652 | 5.78% |
| Fresh, 80 | 854,985 | 789,533 | 65,452 | 7.66% |

The training criterion retained the extension as a bundle because its complete training stream was shorter. Each evaluated stream includes the original dictionary and library, plus 10,645 bits for the new specifications and compressed decoder routines. Both ends share the existing graph runtime. The encoder pays for rule IDs, graph-mode flags, source and destination addresses, positions of reconstructed edges and required arguments. Held-out graph bodies saved 56,297 and 76,097 bits before the extension cost. The three instructions were called 302 / 498 / 128 times on historical and 277 / 595 / 87 times on fresh, in table order. An independent read from the packed bytes reconstructed all 240 graphs in training and the two holdouts, preserving record order and floating-point bit patterns. The JSON reports the byte-stream hashes and individual graph measurements. [Full results](results.json)

| Enabled rules | Historical savings | Fresh savings |
|---|---:|---:|
| Consecutive contacts only | 34,630 bits (4.39%) | 64,408 bits (7.53%) |
| Connected pair and three-brick path copies only | 14,749 bits (1.87%) | 22,735 bits (2.66%) |

Each family was separately serialized, charged for the decoder and verified on 160 held-out graphs. Compared with runs alone, enabling copies as well saved another 11,022 and 1,044 bits in the complete streams. The families compete for some of the same contacts and share decoder costs in the combined stream. [Family ablations](ablation.json)

This is a manually implemented encoding of the model's proposals. The reference-copy and port-run operations extend the coding language available to the original search. The results combine the value of the hypotheses with the value of those new operations. No fresh-session model, equal-budget symbolic search with the same operations, human interpretation test, or explicitly unseen-combination split was run.

## Reproduce

Follow the [matched-control setup](../compression_controls/README.md#reproduce) through the frozen placement cache. Run from the project root in the same Python environment.

```bash
export BRICKNET_SOURCE="$PWD/.cache/upstream/bricknet"
export OPENBLAS_NUM_THREADS=1
python experiments/whole_graph_pilot/prompt.py | cmp - experiments/whole_graph_pilot/prompt.txt
python experiments/whole_graph_pilot/evaluate.py
python experiments/whole_graph_pilot/ablation.py
```

These commands reproduce the input and the deterministic verification of the frozen response. A new model session can use the saved prompt for an independent proposal run.
