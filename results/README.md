# Results

## RQ1. Compression beyond ordinary coding

| Library | Added bits | Train | Test | Test bits |
|---|---:|---:|---:|---:|
| stitch | 0 | 0.00% | 0.00% | 924,909 |
| dreamcoder | 0 | 0.00% | 0.00% | 924,909 |
| subdue | 23,020 | 1.40% | -2.44% | 947,447 |
| fixed | 35,409 | 3.46% | 0.31% | 922,023 |
| parameterized | 24,473 | 8.10% | 7.29% | 857,514 |
| mixed | 33,992 | 8.59% | 6.24% | 867,184 |

Ordinary coding uses 924,909 test bits. The mixed library saves 6.24% (95% CI [5.19, 7.36]%).
Parameterized minus mixed has a 95% interval of [0.86, 1.24] percentage points.

Stitch and local DreamCoder have no multi-record rules. The SUBDUE subset was selected on training designs.

## RQ2. Transfer to unseen connections

| Library | Novel | Familiar | Both |
|---|---:|---:|---:|
| fixed | 0 | 3 | 0 |
| parameterized | 19 | 25 | 7 |
| mixed | 17 | 22 | 5 |

Each of 80 additional designs contributes one novel and one familiar brick pair. Coverage requires every contact of a target pair.

## RQ3. Local proposals

| Proposer | Candidates | Selected | Added bits | Test |
|---|---:|---:|---:|---:|
| symbolic | 3,513 | 20 | 2,843 | 4.46% |
| qwen27 | 58 | 10 | 1,004 | 4.62% |
| gemma27 | 17 | 5 | 578 | 4.06% |

Validity is conditional on the 2–4 brick filter applied to the archived proposals. The original prompts allowed 2–6 bricks. No model was queried again.

| Model | Outside range | Valid / in range | Distinct valid | Disconnected / invalid |
|---|---:|---:|---:|---:|
| qwen27 | 2 | 389/483 (80.5%) | 374 | 87/94 |
| gemma27 | 6 | 76/235 (32.3%) | 67 | 152/159 |

Differences in test savings use 10,000 paired design resamples with frozen libraries.

- qwen27 minus symbolic saved 0.16 percentage points (95% CI [-0.01, 0.29]).
- qwen27 minus gemma27 saved 0.56 percentage points (95% CI [0.35, 0.81]).
- symbolic minus gemma27 saved 0.40 percentage points (95% CI [0.12, 0.75]).

| Compared with symbolic | Intersection | Union | Jaccard | LLM only | Symbolic only |
|---|---:|---:|---:|---:|---:|
| qwen27 | 4,161 | 4,601 | 90.4% | 185 | 255 |
| gemma27 | 3,706 | 4,617 | 80.3% | 201 | 710 |

## Local rule reuse

Each column counts rules used in at least that many distinct test designs.

| Type | 1 | 2 | 3 | 5 | 10 | 20 | 40 | 60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Parameterized (64) | 52 | 48 | 41 | 37 | 28 | 11 | 1 | 0 |
| Fixed-type (102) | 35 | 17 | 10 | 4 | 0 | 0 | 0 | 0 |
