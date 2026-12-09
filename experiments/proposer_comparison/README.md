# Matched 27B proposal comparison

Qwen3.6-27B, Gemma 3 27B IT and coverage-based program search receive 80 identical complete training graphs in two fixed shuffled partitions, eight designs per prompt. Their frozen libraries are tested on the original two cohorts of 80 designs each. The main outcome is additional net storage saved by construction rules over the existing codec. See the [protocol](protocol.md) and [panel and test row manifest](design.json).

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
