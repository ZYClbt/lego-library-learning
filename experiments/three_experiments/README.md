# Three controlled LEGO library-learning experiments

Run from the LEGO project root using the BrickNet environment. The initial preparation step regenerates the two temporary caches consumed by the hierarchy experiments.

```sh
PYTHONPATH=scripts python experiments/dsl_hierarchy/prepare.py
PYTHONPATH=scripts python experiments/three_experiments/cv.py
PYTHONPATH=scripts python experiments/three_experiments/layout.py
PYTHONPATH=scripts python experiments/three_experiments/resegment.py
PYTHONPATH=scripts python experiments/three_experiments/fresh.py
PYTHONPATH=scripts python experiments/three_experiments/confirm.py
```

cv.json records complete folds and prefix scores; cv_defs.json stores the final upper libraries. layout.json and resegment.json contain definitions and reconstruction metrics on the original cohorts. fresh_flat.json includes the fixed-seed new cohort IDs. fresh_results.json and layout_audit.json include the new cohort evaluation and the fixed-call layout reuse ablation. See results_zh.md for the report.
