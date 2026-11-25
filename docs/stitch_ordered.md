# Ordered Stitch baseline

## Environment and reproduction

From the project root on Apple Silicon:

```bash
CONDA_SUBDIR=osx-arm64 conda create -y -n lego-library-learning python=3.10 pip
conda run -n lego-library-learning python -m pip install --only-binary=:all: -r requirements.txt
conda run -n lego-library-learning python scripts/stitch_ordered.py
```

The experiment reads the existing pilot graphs, catalog, official validation graph archive and validation row list from the frozen component evaluation.

## Encoding and measurement

Each complete assembly is one Stitch input. A right-associated sequence preserves the original order of all part declarations and contact statements, including interleaved contacts. Part identifiers, handles, port indices, colors and original floating-point literals remain visible. No graph grouping or paired-placement operation is supplied. Train on 80 models with at most 13 inventions, arity up to three, one thread, and no curried bodies or metavariables. Apply the same abstractions to all 158 previously selected validation models.

For the byte comparison, a sequence prints as lines; a macro in tail position prints with an explicit return. The primitive-only rendering is checked against the previous DSL text. Charge the actual rendered calls, arguments and entire function-definition file. Keep the primitive representation if a rewrite does not shorten a model. Expand the rendered result back through the graph interpreter and verify each field's dtype, shape and bytes. Coverage counts models that actually get shorter. A macro can compress syntax or predictable identifiers without denoting a connected component.

## Learned abstractions

Inspection of all 13 definitions found seven single-contact templates with a fixed destination port (0 through 6), the stud family and a shared negative-zero yaw expression. Four abstractions encode individual yaw constants, including negative zero; one wraps a part declaration and one joins two arbitrary statements to a continuation. The latter binds two independent statements. It imposes no equality between their anchors or child part types. None of these definitions describes the paired-placement relation.

The run limits arity to three and disallows curried bodies/metavariables. Results describe this budget and encoding; nested functions remain possible. The graph-based paired library and Stitch can both shorten source text, but the functions they discover play different roles. Stitch can abbreviate primitive notation and sequence scaffolding. Whole-model coverage here is byte-saving coverage, not evidence of an assembly-level motif.

## Measured results

Training search took 47.76 seconds on the local ARM64 CPU. All 80 training models and all 158 validation models reconstructed exactly. Training used 203,988 program bytes plus 886 definition bytes against 252,290 baseline bytes (73 shortened models). On validation, the native Stitch rewrite cost went from 7,715,232 to 5,902,686 (1.307×); that internal score is separate from the UTF-8 comparison below.

| Frozen method on validation | Shorter designs | Program bytes | Library bytes | Net bytes saved |
|---|---:|---:|---:|---:|
| Ordered Stitch | 135/158 | 372,903 | 886 | 71,070 |
| Paired placements | 115/158 | 410,992 | 3,504 | 30,363 |
| Fixed components and paired placements | 121/158 | 409,246 | 6,446 | 29,167 |
| Fixed components | 17/158 | 442,406 | 2,942 | −489 |

The common primitive baseline is 444,859 bytes. The full expanded Stitch library is generated locally at `data/bricknet/stitch_ordered/library.lego`. All 13 definitions occurred in shortened validation programs.

## Where the held-out byte savings come from

The table accounts for direct calls in the 135 validation programs retained in rewritten form. A contact template gets credit for its entire expansion, including the nested negative-zero yaw. Each family pays for its definitions once. These are contributions to the frozen encoding; retraining without a family could produce different calls.

| Function family | Direct calls | Gross bytes saved | Definition bytes | Net bytes saved |
|---|---:|---:|---:|---:|
| Four yaw constants (fn_1, fn_7–9) | 2,920 | 45,977 | 175 | 45,802 |
| Seven single-contact templates (fn_3–6, fn_10–12) | 1,877 | 44,574 | 577 | 43,997 |
| Part declaration (fn_2) | 2,403 | 14,418 | 68 | 14,350 |
| Statement sequence (fn_0) | 3,941 | −33,013 | 66 | −33,079 |
| Total | 11,141 | 71,956 | 886 | 71,070 |

For the three local families, multiply each literal expansion's byte difference by its direct call count. Attribute the remaining difference to sequence rendering, including nested calls and explicit returns. In primitive text, successive statements already cost only a newline separator. Stitch learns over explicit sequence nodes, so a sequence abstraction can reduce its native cost while adding bytes to the printed DSL.
