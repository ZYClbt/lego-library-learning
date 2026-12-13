# RQ1 baseline training

Run from the repository root after [preparing BrickNet](../README.md#prepare-the-data-for-a-full-run).
All three methods use the same 80 training designs on CPU. The default reproduction
script uses [saved libraries](../inputs/baselines/) and skips these optional steps.

## Setup

```bash
python -m pip install stitch-core==0.1.25 frozendict==2.4.6
git clone https://github.com/ellisk42/ec.git .cache/upstream/dreamcoder
git -C .cache/upstream/dreamcoder checkout cb0e63f5c33cd2de360b791038b0f5272750270e
git clone https://github.com/holderlb/Subdue.git .cache/upstream/subdue
git -C .cache/upstream/subdue checkout f33567dea2fa7e9595c27b807f16b120a7bdebb2
```

## Train

```bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m baselines.stitch
python -m baselines.dreamcoder
python -m baselines.subdue
```

| Entry | Search | Reference output in `.cache/baselines/` |
|---|---|---|
| [Stitch](stitch.py) | Ordered programs, 13 iterations, maximum arity 3 | `stitch.lego` · 13 field abbreviations |
| [DreamCoder](dreamcoder.py) | Local proposals from 96 frequent statements, up to two candidates per round for three rounds, whole-program scoring | `dreamcoder.lego` · two inventions |
| [SUBDUE](subdue.py) | Directed attributed graphs, beam width 4, 7,060 expansions allowed | `subdue.json` · 1,465 patterns before selection |

## Compare and score

```bash
diff -qr inputs/baselines .cache/baselines
LEGO_BASELINES=.cache/baselines LEGO_RESULTS=.cache/refit python -m experiments.rq1.baselines
diff results/rq1/baselines.json .cache/refit/rq1/baselines.json
```

The [scorer](../experiments/rq1/baselines.py) checks that Stitch and DreamCoder
learned only single-record or field expressions. It selects SUBDUE patterns on
training data (377 in the paper) before testing. Both comparisons are silent on an exact match.
