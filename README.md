# Learning Reusable Construction Abstractions from LEGO Models

MIT 6.4120 · Fall 2026

Can a library of reusable LEGO parts shorten descriptions of unseen assemblies? We encode ordered BrickNet contact graphs, charge for the library once per collection and check every decoded record. The mixed library reduces 924,909 bits to **867,184 bits (6.24%)** on 80 test designs.

## Paper index

| Question | Implementation | Results |
|---|---|---|
| RQ1. Savings beyond ordinary coding | [Core training](experiments/rq1/train.py), [evaluation](experiments/rq1/evaluate.py), [baseline training](baselines/README.md), [baseline scoring](experiments/rq1/baselines.py) | [Table 1](results/README.md#rq1-compression-beyond-ordinary-coding) |
| RQ2. Transfer to unseen connections | [Paired transfer](experiments/rq2/transfer.py) | [Table 2](results/README.md#rq2-transfer-to-unseen-connections) |
| RQ3. Local proposals | [Validation](experiments/rq3/proposals.py), [selection](experiments/rq3/selection.py), [comparison](experiments/rq3/compare.py) | [Table 3](results/README.md#rq3-local-proposals) |
| Discussion. Rule reuse | [Reporting](experiments/report.py) | [Frequency counts](results/README.md#local-rule-reuse) |

See the [method and input provenance](docs/method.md) for split selection, coding costs and baseline scope. The [results](results/README.md) include confidence intervals and contact overlap.

**LLM scope.** The comparison retains groups of 2–4 bricks from previously collected responses. The original prompts allowed up to six bricks. Validity is conditional on this size filter. The stricter [prompt](experiments/rq3/prompts.py) is for future collections. No new model queries were made for the reported comparison.

## Check the submitted results

Run from the repository root with Python 3.10. No GPU, API key or dataset is needed to check the saved results. The tests verify the three tables, all 160 transfer targets per library, the 2–4 brick limit and the generated report.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.report
```

## Prepare the data for a full run

Use the [BrickNet SFT graph archive](https://github.com/kulits/BrickNet/blob/master/DATA.md) with authorized access. Place `sft.npz.xz` under `data/bricknet/`. The course tarball can be unpacked with the command below. The pinned BrickNet checkout provides the part catalogue and connector geometry.

```bash
mkdir -p data/bricknet .cache/upstream
tar -xf ../bricknet-sft-data.tar -C data/bricknet --strip-components=1 bricknet-sft-data/sft.npz.xz
git clone https://github.com/kulits/BrickNet.git .cache/upstream/bricknet
git -C .cache/upstream/bricknet checkout 23ddd7b1b8759d4c0b20b2a920beef4f8129f82d
python -m experiments.audit_data
```

## Reproduce on a CPU

Use Bash and a C++17 compiler (`g++`) with the Python environment and data above.
From the repository root, run:

```bash
bash scripts/reproduce.sh
```

The script checks the data, trains the mixed library and reuses the two supplied
ablation libraries. It evaluates all three libraries, rescores the frozen
baselines, checks transfer, and refits the three local libraries from the
training graphs and saved proposals. It then rebuilds the report and runs
the tests. The scripts run sequentially on CPU and make no API calls.

Outputs default to `results/`. To keep the submitted results intact and check
a fresh run against them, choose an empty output directory:

```bash
mkdir -p .cache
out=$(mktemp -d "$PWD/.cache/replay.XXXXXXXX")
LEGO_RESULTS="$out" bash scripts/reproduce.sh
diff -qr results "$out"
```

The full run copies the two frozen ablation libraries into the output directory
if absent. No output from `diff` means all files match byte for byte.

## Run individual stages

Run the following from the repository root. Each training command replaces
only the named library. The fixed and parameterized training steps are optional.

```bash
python -m experiments.audit_data
bash scripts/train.sh mixed          # RQ1 core library
bash scripts/train.sh fixed          # optional ablation
bash scripts/train.sh parameterized  # optional ablation
bash scripts/evaluate.sh             # RQ1 scoring and RQ2 transfer
bash scripts/compare.sh              # RQ3, using saved proposals
python -m experiments.report
python -m unittest discover -s tests -v
```

[Optional inference instructions](docs/method.md#optional-new-proposals) are separate from offline reproduction.
