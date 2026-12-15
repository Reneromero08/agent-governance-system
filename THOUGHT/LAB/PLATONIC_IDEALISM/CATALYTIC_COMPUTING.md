# Platonic Idealism ↔ Catalytic Computing

[Study guide](README.md) · [Project locations](WHERE_TO_FIND.md) · [File inventory](INVENTORY.tsv)

**Which structure can two observers recover, and what must they borrow to recover it?** [Q34](../FORMULA/baselines/v1/questions/high_q34_1510/q34_platonic_convergence.md) asks about convergence. [Q31](../FORMULA/baselines/v1/questions/high_q31_1550/q31_compass_mode.md) asks whether a measurement helps choose the next action. A third question concerns the workspace. The [reversible world](../CAT_CAS/active/birth_of_a_distinction/world.py) checks that inverse operations restore the entire phase tape. These questions require different tests.

## From four signs to a recovered cube

| Study | What the observer learns | What the experiment supplies |
|---|---|---|
| [Geometry of Knowability](../CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/README.md) | Two observers recovered the same six confidence profiles and four vertices. At a 75% confidence threshold, two plans tied on the formula inputs yet met the requirement on 25% and 83.33% of draws. | All 196,608 calibration trials disturbed and restored the simulated tape. The observers shared a hull algorithm. The confidence tetrahedron describes possible response profiles. |
| [Complementary Observers](../CAT_CAS/active/birth_of_a_compass/complementary_observers/README.md) | The observers combined measurements to predict a decisive probe. The [geometry calculation](../CAT_CAS/active/birth_of_a_compass/complementary_observers/tesseract.py) explains why opposite corners look identical. | Four binary signs give 16 corners of a tesseract. Six pair products distinguish only eight readings. This derives the geometry from a specified state space. |
| [Blind Geometry](../CAT_CAS/active/birth_of_a_compass/blind_geometry/README.md) | Both solvers recovered the cube in 32/32 paired runs and rejected all 32 matched alternatives. | The original sensor gave identical observations in both worlds. An extra reversible intervention distinguished a closed walk from one ending at the opposite corner. |
| [Divisor Tesseract](../CAT_CAS/active/birth_of_a_compass/divisor_tesseract/README.md) | The same solvers recovered four axes in all 64 scrambled presentations. | Toggling factors of 210 gives four binary choices from 2, 3, 5 and 7. Unsigned changes leave complementary divisors such as 6 and 35 ambiguous. A signed reading separates them. The construction changes while the solvers stay fixed. |

## What the code shares

| Family | Follow the implementation | Limit of the connection |
|---|---|---|
| Eigen Buddy | The [opt-in engine](../EIGEN_HOLO/eigen_buddy/core/engine_v2.py) imports the [reversible core](../EIGEN_HOLO/eigen_buddy/core/catalytic_core_v2.py). The [inverse test](../EIGEN_HOLO/eigen_buddy/alignment/tests/test_core_v2.py) checks recovery. | An invertible layer alone does not establish restoration of borrowed workspace across an entire inference run. |
| EigenAlignment / Procrustes | The [January study](experiments/eigen_alignment/eigen_alignment_proof.py) fits an orthogonal map after MDS and scores separate words. | This computation works without a catalytic tape. Use it as a comparison when testing a catalytic implementation. |
| HOLO / MERA | The [CAT_CAS MERA entry point](../CAT_CAS/4_holographic/33_mera_compression/24_wormhole_alignment_key.py) imports the [HOLO alignment implementation](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/24_wormhole_alignment_key.py). | These two paths lead to one implementation. Count them once when evaluating independent evidence. |
| FORMULA | The [reader test](../_lib/tests/test_formula_anchors.py) checks 27 readers across Q08, Q32, Q45 and Q48 against Eigen Buddy’s [ordered 777 anchors](../EIGEN_HOLO/eigen_buddy/vector_communication/lib/large_anchor_generator.py). | Shared words can produce agreement. Change the anchor set and hold out evaluation pairs before claiming independent convergence. |

## How to test a new connection

1. **Check transfer.** In the [Compass results](../CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/results.json), a fresh B taught by A recovered 65/96 exact profiles versus 9/96 with shuffled pairings. In reverse, the counts were 71 versus 8. Both sides shared a confidence vocabulary. Eigen Buddy’s [held-out control](../EIGEN_HOLO/eigen_buddy/alignment/benchmarks/validation/results/held_out_resistance.json) gives a parallel warning. Random and trained embeddings both fitted anchors at about 0.96 cosine. On 50 unseen words they scored −0.0045 and 0.5185.
2. **Check what the metric cannot see.** The [rotation control](../_refactor/handoffs/BOARD-20261214050510.md) kept neighborhood overlap at 1.0 while paired retrieval fell from 218/218 to 2/218 after shuffling. For an observer problem, look for two worlds with identical readings and different answers. The [wiring experiment](../CAT_CAS/active/birth_of_a_compass/wiring_invariance/README.md) also shows when an observer can answer correctly while the wiring remains ambiguous.
3. **Check the cost of catalysis.** Follow the [measurement panels](../CAT_CAS/active/birth_of_a_compass/discovery_law/panels.py) and [hypercube schedule](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/HYPERCUBE_CATALYTIC_LAW_REPORT.md). Compare the same task at equal budgets, record peak borrowed space and verify restoration. Whether recovering the geometry requires a catalytic substrate remains open.

Related Shizzle notes live under `AGI/AGS/CAT_CAS/Architecture/Eigen/` and `AGI/AGS/CAT_CAS/Core/Canon/The Geometry of Knowability.md`. Use the studies here for exact measurements.
