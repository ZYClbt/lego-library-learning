# Independent language model versus program search

With the same three complete training designs, a shared executable rule language and ten proposal slots, coverage-based program search found a more effective frozen library on both held-out cohorts. Over the existing construction encoder, its rules saved **9.86% and 11.84%**, compared with **1.44% and 2.68%** for Gemma 3 12B with grammar-constrained decoding. Restricting scoring to brick constructions preserved the direction of the comparison. The model also nominated a branched construction absent from the search list that was used 51 times.

[Rules and effects figure (PDF)](comparison.pdf) · [PNG](comparison.png) · [Frozen Gemma nominations and raw generation](constrained.json) · [Frozen program-search nominations and training coverage](program_search.json) · [Full results and per-design effects](constrained_metrics.json)

## Matched design

Both proposers saw the complete 66-, 61- and 82-brick graphs from training rows 6, 1060 and 1740. They received the same part labels, colors, ports and exact contact attributes. Gemma read the serialized records in a new single-turn context. Search read the underlying records used to construct that serialization. Neither proposer read the earlier project's conversations, held-out results or previous candidates. Downstream scoring uses the identical, already frozen 80-design-trained construction encoder for both lists.

The supplied language has 18 copy rules (six connected shapes, three minimum-contact thresholds) and 54 arithmetic contact runs (source and destination strides and a minimum length). Copies reproduce the corresponding part, color and complete interfaces in a second, disjoint occurrence in the same graph. A three-brick fork has one brick with two outward links; the merge reverses those directions. RUN rules only shorten the storage of port records. Operations and allowed parameters are available to both proposers. Neither can invent a new primitive or modify the decoder. [Exact prompt](prompt.txt) · [Protocol](protocol.md)

The search enumerated all 72 rules. At each step it selected the rule covering the most additional target-contact slots in the three input graphs, using the frozen tie-breaks and stopping at ten. Gemma and search had the same **nomination budget**; they used different internal procedures and compute. There was no selection based on holdout performance. After freezing each list, the shared scorer greedily selected disjoint calls, chose a no-call fallback for each graph, and encoded all residual records and ordering. Each cohort independently paid for all nominated definitions, decoder routines and calls. Every nonempty result in the table was decoded from a packed stream and compared against all 80 original ordered graphs, including floating-point bit patterns.

## Model and two decoding conditions

The independent local checkpoint was **google/gemma-3-12b-it**, loaded offline from the cluster's shared model store. Both runs used one NVIDIA H100 80 GB, BF16, PyTorch 2.8.0+cu128, Transformers 5.5.0, Python 3.10.0, SDPA attention, seed 966, greedy decoding with no sampling, a 768-token generation cap, and the native chat template. The identical 9,297-token input included every graph record. [Checkpoint identity, config hashes and shard sizes](checkpoint.json)

1. **Unrestricted protocol.** Gemma wrote ten descriptive strings rather than canonical instructions. The predefined parser accepted zero. The effective empty extension reproduced the existing encoder with zero additional savings on both cohorts. Seven descriptions mentioned copy shapes; several run descriptions omitted both strides. They were never manually translated. [Original transcript and parsing](language_model.json) · [Scores](metrics.json)
2. **Format-controlled follow-up.** After the formatting failure and before inspecting the held-out scores, a fresh pass used the identical prompt. At each step the token mask allowed only a valid prefix of a JSON list of unique legal rules, including early termination. Gemma generated 94 tokens and nominated ten legal rules. No person chose their identities or filled missing arguments. The search list stayed frozen throughout. This follow-up answers the substantive rule-selection question when both sides can produce executable output.

The runs used standard Slurm scheduling, one GPU at a time. Job 454771 ended before inference because the installed environment lacked the optional device-map helper. Job 454774 completed unrestricted generation in 6:05; job 454786 completed constrained generation in 0:21. They used the existing environment without installing packages. The remaining scoring jobs used CPU.

## Held-out results

Positive values are net bits saved relative to the existing frozen construction library (789,720 historical bits, 854,985 fresh bits). Each row evaluates the named subset as a complete library. A run-only subset can outperform the combined list because definitions, rule IDs and competition among calls change when adding copy rules.

| Frozen proposals | Historical net bits | Historical reduction | Fresh net bits | Fresh reduction |
|---|---:|---:|---:|---:|
| Gemma, all ten | +11,407 | 1.44% | +22,929 | 2.68% |
| Program search, all ten | +77,854 | 9.86% | +101,191 | 11.84% |
| Gemma, multi-brick copies only | −2,147 | −0.27% | +8,832 | 1.03% |
| Program search, multi-brick copies only | +15,160 | 1.92% | +23,370 | 2.73% |
| Gemma, port runs only | +4,314 | 0.55% | +5,566 | 0.65% |
| Program search, port runs only | +73,594 | 9.32% | +105,960 | 12.39% |

**Which rules differed?** The lists shared two port rules (steps +1/+2 and +2/+1, minimum two contacts). The two shared choices alone saved 2,626 / 1,421 bits. Program search nominated a broad pair-copy rule used 436 times and a +1/+1 port run used 1,045 times across both cohorts. Gemma favored more demanding rules; six of its ten had no exact match in the three input graphs, compared with zero for program search. Absence from these three examples did not prevent a later held-out match. [Shared-only re-encoding](constrained_shared.json)

**Concrete model-only choice.** Gemma's outward fork with at least two contacts per link was used in fresh design 26315. The encoder copied the subassembly at brick IDs (1, 29, 30) to (42, 64, 65). In both cases a 3030 connects to two 4864b parts, with two contacts per link. The full search library did not include this rule. Its other calls could cover some of these records. The combined-library comparison measures net storage without attributing all overlapping savings to any one rule.

This is one checkpoint, one prompt, one greedy pass per decoding condition and three training examples. The grammar and scoring procedure were supplied by the researchers. The experiment supports a comparison of these two frozen proposal procedures in this setting; a general ranking of language models and symbolic methods would require additional models, graph samples and prompts.

## Reproduce

From the repository root, use the [matched-control setup](../compression_controls/README.md#reproduce) to materialize the frozen datasets, original placements and part geometry. The committed candidate lists allow CPU-only reproduction of every score.

```bash
export BRICKNET_SOURCE="$PWD/.cache/upstream/bricknet"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/proposer_comparison/search.py
python experiments/proposer_comparison/score.py
python experiments/proposer_comparison/score.py --model-file constrained
python experiments/proposer_comparison/diagnostic.py --model-file constrained
python experiments/proposer_comparison/report.py
```

To repeat offline Gemma generation on this cluster, check the account queue before submitting each single-GPU job. Run the unrestricted job with `sbatch experiments/proposer_comparison/infer.sbatch` and the constrained job with `sbatch experiments/proposer_comparison/infer.sbatch constrained` after it finishes. The jobs write new transcripts beside the scripts. Job 454788 ran the frozen constrained comparison and shared-only diagnostic on CPU.
