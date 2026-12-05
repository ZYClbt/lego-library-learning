# Nested calls over frozen LEGO components

The 75 single-layer rules operate on individual bricks. Their [catalogue](graph_rule_catalogue_zh.md) groups them by graph shape and shows the type equalities, directed contact multiplicities, recurring component support, and number of actual training calls.

For this second-layer experiment, the 42 previously learned fixed component functions form the vocabulary. Match each function with its original type, color, port and numeric constraints and require all internal contacts. Keep one alignment per function and brick set. Enumerate connected groups of two or three pairwise disjoint component instances linked by stud contacts. Align the component roles and the local endpoints of every cross-component contact. Fit common literal and shared parameter values across occurrences and retain groups present in two or more training models. Each generated function calls its child functions, then emits the cross-component contacts.

| Split | Models | Models with a nested match | Distinct nested functions matched | Verified occurrences |
|---|---:|---:|---:|---:|
| Training cohort | 80 | 7 | 17 | 47 |
| Previously fixed held-out cohort | 80 | 0 | 0 | 0 |
| Remaining size- and stud-filtered SFT models | 7,148 | 4 | 14 | 28 |

The primary held-out cohort had no exact executable instances of the 42 child functions. The wider scan was supplementary, with the nested and child libraries frozen. A necessary inventory check skipped models incapable of containing the children of any frozen nested function. Each successful call was expanded into the original statement slots and every field in the resulting full model graph was checked for byte-exact equality. Counts include overlapping candidates. The current experiment does not select an optimal library or estimate net compression. Child function identities are fixed. None of the 17 calls the same child function twice. This search covered direct contacts between learned components and did not include single primitive bricks as independent parent-level units.

## A 24-brick example

The function h015 calls g788 (16 bricks) and g944 (8 bricks), then joins port 9 of local brick 0 in the first component to port 3 of local brick 5 in the second. Its connection angle is a parameter. The training model rows were 21606 and 31303. Additional SFT rows 3000 and 9842 match the frozen function. This example was chosen for its simple single contact and for having observable out-of-training matches. The dataset does not establish that these are independent design families.

![The two child components and h015 in two builds](../results/nested_components/h015.png)

[Executable second-layer definitions](../results/nested_components/library.lego) · [Exact witnesses](../results/nested_components/witnesses.json)

Run from the project root with the existing local SFT data:

```bash
python scripts/catalogue_graph_rules.py
python scripts/nested_components.py
python scripts/render_cohort_gallery.py /path/to/extracted/glb --nested-example
```
