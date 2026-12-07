# Project documents

## Start here

- [Project handoff (Chinese)](project_handoff_zh.md) covers the current model, three evaluation cohorts, evidence, server commands and next experiments.
- [Reproduction entry point](../scripts/reproduce_current.py) checks saved results or reruns the current study.

## Proposal and earlier study

- [Earlier fixed-component report (Chinese)](method_results_zh.md) asks whether two-brick components transfer and whether hierarchy improves on the same frozen first layer.
- [Final proposal, TA feedback, and updates](9.66_final_proposal.md) includes the BrickBench-Runs pilot plan. The [original proposal PDF](9.66_final_proposal.pdf) is also available.
- [Original LEGO project description](ta_lego_proposal.md) from the TA-endorsed project list.

## Supplementary experiments and background

- [Full method comparison (Chinese)](method_comparison_full_zh.md) preserves the original benchmarks, ablations, and diagnostics.
- [Data source review (Chinese)](lego_data_sources_zh.md) compares BrickNet, LDraw OMR, and MEPNet and discusses how BrickGPT could contribute candidate structures.
- [Literature and research plan (Chinese)](lego_research_plan_zh.md) covers related work, baseline models, and possible experiments. The final proposal makes the human study optional.
- [Construction language design](dsl_design.md) connects the pilot motifs to related work and a proposed DSL experiment.
- [Illustrated pilot report (Chinese, PDF)](bricknet_pilot_report_zh.pdf) summarizes held-out component reuse, compression costs, and reconstruction.
- [Ordered Stitch baseline](stitch_ordered.md) documents the Conda environment, encoding and comparison.
- [Research framework (Chinese)](research_framework_zh.md) outlines the research questions, experimental factors, and evaluation. A [one-page PDF](research_framework_zh.pdf) is available.
- [Three-method DSL comparison (Chinese)](method_comparison_zh.md) compares frozen Stitch, SUBDUE, and local-candidate DreamCoder libraries, documents the unrestricted DreamCoder memory limit, and includes a held-out composition probe.
- [Stitch statement-order experiment (Chinese)](stitch_order_ablation_zh.md) tests structural discovery under breadth-first traversal and accounts for lossless ordering metadata.
- [Fixed-component training subset (Chinese)](component_subset_zh.md) documents full-split support checks, size-matched 80-model cohorts, and conditional versus natural-distribution validation.
- [Shared structures in larger models](large_model_recovery.md) compares the component census with executable functions recovered on 80 larger training designs.
- [Inducing graph composition rules](induced_graph_rules.md) tests automatic discovery of repeated child types on a common center.
- [Nested component functions](nested_components.md) tests composition of 42 frozen components and links to the [catalogue of all 75 brick-level rules](graph_rule_catalogue_zh.md).
- [Iterative component learning](iterative_components.md) follows the frozen component library through a third layer and tests its stopping condition and transfer.
- [Rotation-aware core sharing](rotated_core.md) aligns two children of L3_054 and compares exact reconstruction costs.

- [Interactive atlas of all 75 graph rules (Chinese)](graph_rule_atlas.html) shows type constraints, directed contacts, frozen held-out calls and examples. [Single-image overview](graph_rule_atlas.png).
- [Nine two-brick rules illustrated with held-out builds (Chinese)](two_brick_rules_zh.md) shows the interacting parts and local port numbers.
