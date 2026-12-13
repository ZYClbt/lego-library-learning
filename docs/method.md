# Method and input provenance

## Data and representation

The [manifest](../inputs/splits.json) fixes four disjoint cohorts of 80 designs from BrickNet SFT. Designs have 60–120 bricks and at least 80% stud or hole contacts. Training favors recurring three-brick configurations. The test cohort was sampled without that preference and has been used in earlier project iterations. The [audit](../experiments/audit_data.py) checks the archive digest, inventories, row IDs and transfer targets.

The [wire format](../src/wire.py) preserves ordered brick and contact records, including signed zeros. The [ordinary encoder A](../src/ordinary.py) learns short codes for brick types, colors and yaw on training designs, and groups contact records by brick pair. The [library codec](../src/codec.py) stores calls and uses A for uncovered records. Collections include dictionaries, the design count and definitions. Net savings equal 100 × (L_A − L_R) / L_A. Added library bits exclude the three bits for an empty library in A.

## RQ1. Core and baselines

[Rule fitting](../src/rules.py) aligns connected groups of 2–4 bricks by directed topology, preserving contact multiplicity. Internal records must be unflipped stud contacts with positive-zero rotation. Candidate groups use topology alone, topology with brick-type equality, or topology with exact types. Each pooled definition needs support from at least two distinct training designs after merging. Fixed-type rules fix every brick type. Parameterized rules leave at least one open.

The core optimizes primitive DSL length including definitions. The [selector](../experiments/rq1/selector.cpp) compares a training-only [warm start](../inputs/initialization.json) with an all-candidate start. The warm start seeds eligible rules and spatial helpers. The 8-bit rule ID allows 256 local definitions. [Spatial helpers](../src/spatial.py) infer connector indices. [Compositions](../src/compositions.py) encode repeated units and their joining contacts. At evaluation, [core matching](../src/core.py) compares call addition and pruning under the shared codec.

The [baseline inputs](../inputs/baselines) are frozen training outputs. The default workflow rescores them. [Optional training](../baselines/README.md) runs the original discovery methods on the same 80 training designs. Stitch learned 13 field abbreviations. [DreamCoder](https://github.com/ellisk42/ec/tree/cb0e63f5c33cd2de360b791038b0f5272750270e) with local search learned a yaw abbreviation and one single-contact template. Neither satisfies the multi-record criterion. [SUBDUE](https://github.com/holderlb/Subdue/tree/f33567dea2fa7e9595c27b807f16b120a7bdebb2) produced 1,465 attributed patterns. Training-only selection retains 377 whose nonoverlapping matches repay their definition costs.

## RQ2. Transfer

Each transfer design contains only training-known brick types. A target pair uses two different types and only eligible stud contacts. A pair is familiar if its types connected in either direction by any contact kind during training. The panel specifies one familiar and one novel target per design. A hit requires executed calls to generate every original contact of the target pair.

## RQ3. Local libraries

The models saw two permutations of the training set (seeds 966 and 967), ten groups of eight complete designs per pass. The [archived inputs](../inputs/proposals) retain panel IDs, labels, descriptions, nominations and original prompt and response hashes. They omit out-of-range groups before validation. Two Qwen instances and six Gemma instances were removed, including two disconnected Gemma groups. The remaining instances are checked for valid IDs, connectivity and internal contact attributes before deduplication. Labels and descriptions are excluded from coding costs.

The symbolic proposer and both LLMs use the same fitting procedure. Only the proposed instances count toward training support. Subsequent matching searches all designs. Each local library greedily selects up to 20 rules by net training savings over A, with earlier calls held fixed and no spatial helpers or compositions. Test calls follow selection order. Contact overlap uses the Jaccard index on (design ID, contact position). Intervals use 10,000 paired bootstrap samples of 80 whole designs, with frozen rules and one header per sample.

## Optional new proposals

The historical responses used Qwen3.6-27B and Gemma 3 27B IT via OpenRouter and DeepInfra, with FP8 inference, temperature 0, seed 966 and up to 2,400 output tokens. New requests use the stricter 2–4 brick prompt and schema. They send training graphs to the provider and incur charges. Only run them with permission to share these inputs. Supply `OPENROUTER_API_KEY` in the environment. The commands keep new files in an ignored directory.

```bash
python -m experiments.rq3.infer qwen27
LEGO_RESULTS=.cache/new-results python -m experiments.rq3.compare qwen27 --proposals .cache/new-proposals
```

Use `gemma27` for the second model. New model responses can differ from the submitted comparison.
