# Frozen 27B proposer results

Positive percentages mean additional net savings over the existing library. Each batch of 80 pays for its library and decoder. All 160 designs were decoded exactly for every method and rule condition.

| Test set | Proposer | Construction only | Contact runs only | Combined | Construction calls¹ |
|---|---|---:|---:|---:|---:|
| Pooled (160) | Qwen3.6-27B | +0.92% | +0.00% | +0.92% | 175 |
| Pooled (160) | Gemma 3 27B IT | +1.15% | +0.15% | +2.49% | 292 |
| Pooled (160) | Program search | +1.91% | +11.10% | +11.52% | 968 |
| Historical (80) | Qwen3.6-27B | +0.33% | +0.00% | +0.33% | 84 |
| Historical (80) | Gemma 3 27B IT | +0.69% | +0.11% | +2.05% | 159 |
| Historical (80) | Program search | +1.78% | +9.52% | +10.19% | 524 |
| Fresh (80) | Qwen3.6-27B | +1.47% | +0.00% | +1.47% | 91 |
| Fresh (80) | Gemma 3 27B IT | +1.58% | +0.18% | +2.90% | 133 |
| Fresh (80) | Program search | +2.02% | +12.56% | +12.75% | 444 |

¹ Calls in the construction-only stream. Each family is encoded and charged separately.

## Construction-only differences across the original held-out designs

Paired, stratified bootstrap of graph-body savings with 10,000 draws (seed 969). Results are extra bits saved per design between each pair of methods. The two observed library-cost differences are held fixed. Intervals reflect sampling of designs within batches, conditional on the frozen lists.

- Qwen3.6-27B minus Program search: -101.4 bits/design (95% interval -155.6 to -21.3).
- Gemma 3 27B IT minus Program search: -77.7 bits/design (95% interval -125.0 to -18.4).
- Gemma 3 27B IT minus Qwen3.6-27B: +23.7 bits/design (95% interval -12.8 to +57.6).

## Which rules were used?

COPY reuses a matching assembly elsewhere in the same design. Pair, chain, fork and merge describe the directed connections among its bricks. The last number is the minimum number of contacts per link. RUN stores a progression of ports for two bricks using two step sizes and a minimum length. Both families can appear in the combined stream.

| Proposer | Frozen COPY / RUN | COPY / RUN calls in combined streams | Rules used / selected | Designs with positive construction-body savings |
|---|---:|---:|---:|---:|
| Qwen3.6-27B | 2 / 0 | 175 / 0 | 2 / 2 | 62 / 160 |
| Gemma 3 27B IT | 5 / 5 | 299 / 485 | 10 / 10 | 97 / 160 |
| Program search | 1 / 9 | 812 / 2,919 | 10 / 10 | 139 / 160 |

### Sensitivity to training group composition

There are ten panels in each shuffled pass. Each training design appears once per pass. Counts below describe repeated selections, conditional on the two partitions.

| Proposer | Unique nominations across 20 panels | Mean nominations per panel | Most frequent nomination (panels) | Calls copying 3+ bricks in construction-only streams |
|---|---:|---:|---|---:|
| Qwen3.6-27B | 2 | 1.0 | `COPY/pair/4` (19/20) | 26 |
| Gemma 3 27B IT | 24 | 10.0 | `RUN/2/4/2` (20/20) | 292 |
| Program search | 17 | 10.0 | `RUN/1/1/2` (20/20) | 0 |

### Examples from decoded holdout streams

- Qwen3.6-27B, COPY: its most-called rule, `COPY/pair/4`, was used 149 times. In held-out row 61516 it copied bricks [17, 7] onto brick positions [37, 31], accounting for 4 contact records.
- Qwen3.6-27B, RUN: no calls.
- Gemma 3 27B IT, COPY: its most-called rule, `COPY/fork/1`, was used 113 times. In held-out row 61516 it copied bricks [12, 15, 13] onto brick positions [39, 43, 44], accounting for 2 contact records.
- Gemma 3 27B IT, RUN: its most-called rule, `RUN/2/1/2`, was used 289 times. In held-out row 27999 it encoded the contact sequence between brick positions [0, 1], accounting for 4 contact records.
- Program search, COPY: its most-called rule, `COPY/pair/1`, was used 968 times. In held-out row 12923 it copied bricks [62, 59] onto brick positions [70, 66], accounting for 3 contact records.
- Program search, RUN: its most-called rule, `RUN/1/1/2`, was used 1,372 times. In held-out row 27999 it encoded the contact sequence between brick positions [4, 0], accounting for 6 contact records.

## Accounting for library cost

| Proposer | Reference bits (160) | Construction gross bits saved | Construction extension cost (bits) | Construction net bits saved |
|---|---:|---:|---:|---:|
| Qwen3.6-27B | 1,644,705 | 35,850 | 20,730 | 15,120 |
| Gemma 3 27B IT | 1,644,705 | 39,995 | 21,082 | 18,913 |
| Program search | 1,644,705 | 51,880 | 20,538 | 31,342 |

![Nominated rules and net savings](comparison.png)
