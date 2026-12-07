# Proposing spatial functions during construction-library selection

The experiment starts with an empty spatial library and the same 156 construction candidates as the fixed-template experiment. After selecting plain construction rules, it mines the ordered connector positions in currently packed training calls. For a given offset shape, it fits a constant center displacement or a coordinate-wise affine displacement from two observed part extents, and checks that the predictor reproduces the actual port IDs. Candidate support must span two training designs. At least two caller-supplied port arguments are required per role.

Each round shortlists up to nine candidates by estimated additional port-argument savings after function-definition cost. It then reselects construction rules and spatial helpers with the previous selector and exact serialized program and library costs. The next round proposes from roles with no spatial helper in the currently selected training calls. The loop stops after three rounds or the first round without a training improvement. This is a bounded local search. A function predicts a fixed layout of offsets with a center that can shift with part dimensions. Variable spacing between offsets is outside this search family.

Run from the project root with the project Python environment active:

```sh
clang++ -O3 -std=c++17 experiments/shared_spatial/select.cpp -o /tmp/lego_select
LEGO_SELECTOR=/tmp/lego_select PYTHONPATH=scripts python experiments/adaptive_spatial/adaptive.py
PYTHONPATH=scripts python experiments/adaptive_spatial/compare.py
PYTHONPATH=scripts python experiments/adaptive_spatial/audit_calls.py
```

The frozen library and round history are in frozen.json. The spatial decoder and all selected definitions are charged once per split. metrics.json records exact byte totals, reconstruction checks and usage. novel_calls.json checks every held-out use of a newly defined function against all ten historical patterns on the same part, connector family and ordered port list.
