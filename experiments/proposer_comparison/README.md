# Matched 27B proposal comparison

Qwen3.6-27B, Gemma 3 27B IT and coverage-based program search receive 80 identical complete training graphs in two fixed shuffled partitions, eight designs per prompt. Their frozen libraries are tested on the original two cohorts of 80 designs each. The main outcome is additional net storage saved by construction rules over the existing codec. See the [protocol](protocol.md) and [panel and test row manifest](design.json).

The frozen comparison found net construction-only savings of 0.92% for Qwen, 1.15% for Gemma and 1.91% for program search. Gemma made 292 calls to three- or four-brick constructions. The program selected a two-brick rule that fired 968 times. With contact runs also enabled, program search saved 11.52%. Scope is limited to selection within the supplied 72-rule language and the two original holdouts. [Results, examples and chart](results.md)

Frozen nominations and full inference settings are in [Qwen](qwen27.json), [Gemma](gemma27.json) and [program search](program_search.json).

From the repository root, after the data and baseline setup in the project README:

```bash
export BRICKNET_SOURCE="$PWD/.cache/upstream/bricknet"
mkdir -p .cache/lego/benchmark
python experiments/proposer_comparison/prepare.py
python experiments/proposer_comparison/search.py
sbatch experiments/proposer_comparison/infer.sbatch qwen27
sbatch experiments/proposer_comparison/infer.sbatch gemma27
# After all three frozen JSON lists exist:
sbatch experiments/proposer_comparison/score.sbatch qwen27 gemma27 program_search
# After scoring:
python experiments/proposer_comparison/report.py
```

Each GPU job uses one H100 and checkpoints completed panels for restart. The default model directories are set in infer.py. Set LEGO_MODEL_PATH for a different local copy of the same checkpoint. The frozen files include the chat configuration, software versions, prompt hashes, token counts and nominations. Model weights stay outside Git.

Gemma 3 27B IT uses the BF16 shards corresponding to Google revision `005ad3404e59d6023443cb575daa05336842228a`, verified by SHA-256 against the official weight manifest. On a single H100 the one-pass prefill ran out of memory on the third panel. The scored run repeats all twenty panels with a 2,048-token chunked prefill and retained attention cache. Of the two training panels completed under both settings, one yielded identical nominations and the other shared nine of ten rules, with two positions differing in its ordered list. Only the full chunked run enters the evaluation. [Prefill comparison](gemma_prefill_check.json)
