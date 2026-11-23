# Designing a small LEGO construction language

The design decision is how much knowledge to put in the initial language. The experiment can then test what additional structure a learner recovers from the 80 pilot assemblies.

| Work | Design decision to borrow | Consequence for this project |
|---|---|---|
| [BrickNet](https://github.com/kulits/BrickNet/blob/master/DATA.md) and [BrickAgent](https://github.com/kulits/BrickAgent#usage) | BrickNet represents contacts between specific local connectors. BrickAgent exposes connector-based attachment in Python. | Reuse the part catalog, port numbering and joint semantics. Build a small interpreter in Python with a graph as its output. |
| [ShapeAssembly, Jones et al., 2020](https://arxiv.org/abs/2009.08026) | A small vocabulary includes attachment and explicit symmetry operations on cuboids. | Treat symmetry as a modeling assumption when supplied in the initial vocabulary. Learning where to apply it and discovering the operation itself are different experiments. |
| [ShapeMOD, Jones et al., 2021](https://rkjones4.github.io/shapeMOD.html) | Recurring instruction sequences become macros with shared parameters. Its four-leg base exposes leg size and spacing. The objective accounts for calls and free parameters. | Charge for arguments such as brick types, colors and anchor sites. A macro that simply moves all placement choices into its argument list may save little. |
| [ShapeCoder, Jones et al., 2023](https://rkjones4.github.io/shapecoder.html) | The input is a primitive decomposition; both abstractions and programs using them are inferred. | Match local graph structure independently of node numbering or a chosen traversal. BrickNet already supplies connectivity, which narrows candidate search. |

## Pilot experiment

Use two primitive statements: declare a typed, colored part instance and record a typed contact between two instance ports with its joint parameters. Execution constructs a labeled multigraph. Preserve every contact, including additional contacts between already-declared bricks. Carry non-stud contacts through the primitive encoding while restricting the first macro search to stud contacts. Check round-trip equality up to node renaming, including ports, colors and joint parameters.

Start with the two door-rail plates attached to a 2×6 plate in SFT rows 20557 and 27377. A fixed macro could expand to the three parts and their internal contacts, returning handles for contacts with the surrounding assembly. Next allow two placements to share a child type and child-side contact specification while keeping anchor sites and colors as arguments. The pilot found 391 overlapping pairs in 65 models under this relaxed match. Their counts provide candidate proposals. The actual savings depend on parameter costs and on which occurrences can be used together.

Compare primitive-only, fixed-macro and parameterized-macro libraries with the same underlying contact encoding. Score the library definitions plus rewritten training programs. Freeze the library before measuring held-out program length and reconstruction. For a claim about compositional generalization, reserve combinations of familiar components and rules. The current pilot statistics are exploratory. [Pilot results](../data/bricknet/pilot/README.md)
