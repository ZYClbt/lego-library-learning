# Frozen large-cohort binary benchmarks

The training set, historical holdout and fresh holdout contain 80 BrickNet designs each. Each held-out cohort is encoded independently in the row order stored in the repository. Savings equal primitive DSL bits minus complete stream bits, including the frozen definitions once per cohort. The decoder knows the method, graph schema, part catalogue and fixed coding conventions. Results are conditional on these codecs. An unfinished search has no held-out score.

| Encoder | Historical bits | Fresh bits | Historical savings | Fresh savings |
|---|---:|---:|---:|---:|
| Primitive DSL | 1,325,820 | 1,413,866 | 0.00% | 0.00% |
| Current construction and composition library | 1,160,874 | 1,242,290 | 12.44% | 12.14% |
| Stitch, all 13 original frozen field macros | 867,182 | 924,057 | 34.59% | 34.64% |
| DreamCoder, all two frozen local-proposal inventions | 1,335,725 | 1,422,967 | −0.75% | −0.64% |
| SUBDUE, all 1,465 discovered exact patterns | 1,479,400 | 1,568,760 | −11.58% | −10.96% |
| zlib level 6 on the packed primitive stream | 778,328 | 850,464 | 41.29% | 39.85% |

The current model totals come from the saved [historical](../three_experiments/layout_audit.json) and [fresh](../three_experiments/fresh_results.json) evaluation of the layout-chain model. Each records 80 verified reconstructions. New baseline measurements decode the emitted stream and check all nodes, ordered contacts, signs of zero and floating-point payloads against the original graphs.

**Stitch.** The historical 80-design training run produced 13 closed field expressions. The binary adapter reads those saved definitions. A populated per-type dictionary uses a reference/escape bit and a fixed-width index or the original literal. When both can encode the same field, the encoder uses the shorter payload. Unused definitions still cost bits. A secondary fit chooses the minimum training-bit subset independently per field, including the definition and escape costs, then freezes it. The nine selected entries yield 839,161 / 894,317 bits (36.71% / 36.75% savings). These results measure storage gains from substituting literal fields. This frozen library has no multi-brick definitions. [Frozen definitions](../../results/large_methods/stitch/library.lego) · [Readback results](stitch.json)

**SUBDUE.** The server run used upstream commit f33567dea2fa7e9595c27b807f16b120a7bdebb2. It retained all discovered patterns and allowed patterns up to the size of the training graph, with upstream beam width 4 and expansion budget 7,060. Search exhausted the beam on 14,121 training contacts. The 80-second Slurm discovery job found patterns with up to nine contacts. Definitions encode their exact attributed nodes and contacts. Calls pay for the native-rank dictionary index, node roles, node positions and original edge slots. A secondary fit examines patterns in native rank order and retains those whose additional nonoverlapping training calls pay for their definition. This kept 377 patterns and yielded 1,362,564 / 1,451,954 bits (−2.77% / −2.69%). The selected patterns were called 60 times in 20 historical designs and 29 times in 12 fresh designs. Native-rank greedy selection is approximate. [Discovered patterns](subdue_patterns.json) · [Readback results](subdue.json)

**zlib.** Each whole primitive stream, including its empty-library and graph-count headers, is big-endian bit-packed with final zero padding and compressed independently with a fresh zlib level-6 context. The byte count includes zlib framing. Within-cohort dictionary adaptation is part of this storage baseline. [Readback results](zlib.json)

**Binary scoring of program macros.** Stitch and DreamCoder share a field and contact grammar. The header encodes four field-dictionary sizes and the number of contact templates, including zero counts. Each contact template encodes its eight field roles as typed constants or argument indices. Each contact pays a reference/escape flag when such templates exist; a call sends its template index and each distinct unbound argument once. Nested field inventions are expanded into the charged contact definition, which allows the same decoder to score a training-selected subset. The full-library result pays for all frozen inventions. For DreamCoder's optional bit selection, compare every subset on the 80 training graphs, then freeze the minimum and evaluate both held-out cohorts.

**DreamCoder.** Server runs use the original symbolic Python backend at cb0e63f5c33cd2de360b791038b0f5272750270e, with the application alarm disabled. The default enumerator and the historical local-proposal variant run separately on the same complete training programs. Slurm granted four and two hours respectively through backfill. The default run (452957) was cancelled by request after 14 min 55 s and had no frozen library. Slurm recorded a peak of 21,128,180 KiB (20.15 GiB). The local run (452966) completed in 32 min 46 s with exit code 0 and peak RSS 11.11 GiB. It selected two inventions, a negative-zero yaw field and a one-contact template that fixes the destination port to 2, the connector to stud and the yaw to negative zero. Under the binary codec the contact template was called 1,039 times in 75 historical designs and 1,161 times in 76 fresh designs. The full library and escape tags made the streams 9,905 and 9,101 bits longer than the primitives. Training-bit selection chose the empty subset; each held-out stream then paid three more bits than the primitive header. As a separate measurement, the old text protocol saved 57,008 UTF-8 bytes on the historical cohort with the very same library. [Frozen inventions](dreamcoder_local.lego) · [Binary results](dreamcoder_local.json) · [Native text evaluation](dreamcoder_local_text.json)

The upstream Python default enumerates and retains canonical three-hole fragments before filtering by cross-program support. In the first training program alone, 66 parts and 156 contacts give 912 positional literal occurrences. Substituting any three creates a distinct nontrivial whole-program candidate. Each canonical copy contains at least 1,356 new Application objects. The 126,009,520 candidates at 48 shallow bytes per Application require at least 7.46 TiB, exceeding the physical RAM on node008. This is a code-derived lower bound on the default's materialization step, not measured RSS. [Upstream enumerator and canonical visitor](https://github.com/ellisk42/ec/blob/cb0e63f5c33cd2de360b791038b0f5272750270e/dreamcoder/fragmentUtilities.py)

## Reproduce

Run from the project root using Python 3.10 with NumPy. The server used Python 3.10.20 and zlib 1.3.2. The DreamCoder Python backend also imports frozendict. These symbolic searches use CPU. Their Slurm jobs request no GPU.

```bash
python experiments/server_baselines/cohorts.py
python experiments/server_baselines/streams.py
python experiments/server_baselines/field_macros.py
python experiments/server_baselines/subdue_bits.py
python experiments/server_baselines/dreamcoder_bits.py experiments/server_baselines/dreamcoder_local.lego
python scripts/reproduce_current.py report
```

The repository contains the frozen Stitch, local DreamCoder and SUBDUE dictionaries used for scoring. To repeat discovery on this cluster, create the two source checkouts and submit the jobs from the project root.

```bash
mkdir -p .cache/upstream
git clone https://github.com/holderlb/Subdue.git .cache/upstream/subdue
git -C .cache/upstream/subdue checkout f33567dea2fa7e9595c27b807f16b120a7bdebb2
git clone https://github.com/ellisk42/ec.git .cache/upstream/dreamcoder
git -C .cache/upstream/dreamcoder checkout cb0e63f5c33cd2de360b791038b0f5272750270e
python experiments/server_baselines/proposal_bound.py .cache/upstream/dreamcoder
sbatch --nodelist=node008 --job-name=lego-subdue --time=02:00:00 experiments/server_baselines/search.sbatch subdue
sbatch --nodelist=node008 --job-name=lego-dreamcoder --time=2-00:00:00 --time-min=04:00:00 experiments/server_baselines/search.sbatch dreamcoder
sbatch --nodelist=node008 --job-name=lego-dc-local --time=2-00:00:00 --time-min=02:00:00 experiments/server_baselines/search.sbatch dreamcoder-local
```

Each job requests 128 GiB and one CPU core. Each Python process has a 128 GiB virtual address-space limit. On the server, the active Python interpreter used an already installed frozendict via a private import path. Job logs and temporary cohort files are in `.cache/lego/benchmark/`.
