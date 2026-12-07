# Joint selection of LEGO construction rules and spatial functions

Run from the LEGO project root with the project's Python environment active.

```sh
clang++ -O3 -std=c++17 experiments/shared_spatial/select.cpp -o experiments/shared_spatial/select
PYTHONPATH=scripts python experiments/shared_spatial/shared.py
```

The training pool contains 156 graph-rule candidates induced from the original 80 larger training designs. The ten affine spatial patterns in spatial_candidates.json were discovered by the previous training-only spatial experiment. Each pattern supplies a callable that returns an ordered list of connector IDs for a part and a connector family. The encoder tries combinations of matching functions across the roles in each construction-rule call. Each selected function is stored once across the library.

The selector starts from the original construction library, toggles construction rules until training net savings stop improving, enables the candidate spatial functions together, then toggles both types of definition using the same objective. Each move repacks competing calls on the training graphs. Net savings subtract all selected definitions, the spatial function dispatcher and the function registry. The procedure finds a local optimum. The held-out evaluator uses the frozen library and checks graph array shapes, dtypes and contents. metrics.json contains the results as well as actual held-out calls and their resolved connectors. The matched control uses the same selector with spatial functions disabled.

For the preliminary experiment that specializes a construction-rule body for each spatial function, compile search.cpp to search in this directory, then run experiment.py in the same way. candidate_seed.json retains the training-only shortlist from the previous specialization run.
