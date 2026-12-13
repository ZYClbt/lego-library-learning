# Learning Reusable Construction Abstractions from LEGO Models

MIT 6.4120 · Fall 2026

Can a library of reusable LEGO parts shorten descriptions of unseen assemblies? We encode ordered BrickNet contact graphs, charge for the library once per collection and check every decoded record. The mixed library reduces 924,909 bits to **867,184 bits (6.24%)** on 80 test designs.

## Paper index

| Question | Implementation | Results |
|---|---|---|
| RQ1. Savings beyond ordinary coding | [Core training](experiments/rq1/train.py), [evaluation](experiments/rq1/evaluate.py), [baselines](experiments/rq1/baselines.py) | [Table 1](results/README.md#rq1-compression-beyond-ordinary-coding) |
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
mkdir -p data/bricknet .cache/upstream logs
tar -xf ../bricknet-sft-data.tar -C data/bricknet --strip-components=1 bricknet-sft-data/sft.npz.xz
git clone https://github.com/kulits/BrickNet.git .cache/upstream/bricknet
git -C .cache/upstream/bricknet checkout 23ddd7b1b8759d4c0b20b2a920beef4f8129f82d
python -m experiments.audit_data
```

## Reproduce on Slurm

Activate the Python environment and make sure a C++17 compiler is available. The default job uses one CPU, no GPU and no external service. It trains the mixed library, scores all three core libraries and the frozen baselines, evaluates transfer, refits all local libraries from saved proposals and runs the checks. The two ablations use the supplied frozen libraries by default.

```bash
mkdir -p logs
squeue --me
sbatch jobs/reproduce.sbatch
```

To refit a specific ablation, submit `sbatch jobs/train.sbatch fixed` or `sbatch jobs/train.sbatch parameterized` before the reproduction job. Wait for training to finish before evaluation. Use the partition configured for your cluster.

## Run individual stages

The same CPU commands work in an allocated shell. Evaluation writes to `results/`. Training replaces only the selected library. The comparison uses the submitted proposals by default.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LEGO_SELECTOR="$PWD/.cache/selector"
g++ -std=c++17 -O3 experiments/rq1/selector.cpp -o "$LEGO_SELECTOR"
python -m experiments.rq1.train mixed
bash jobs/evaluate.sbatch
bash jobs/compare.sbatch
python -m experiments.report
python -m unittest discover -s tests -v
```

[Optional inference instructions](docs/method.md#optional-new-proposals) are separate from offline reproduction.
