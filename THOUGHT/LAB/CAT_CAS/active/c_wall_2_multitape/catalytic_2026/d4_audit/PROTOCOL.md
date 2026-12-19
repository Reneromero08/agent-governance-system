# Degree four and register coordinates

FRAME: calibration
CARRIER: catalytic_tape
GEOMETRY: binary five-shift maps, four input bits and eleven register bits
TAPE-NATIVE LOOP: compare Boolean readouts on the same register before and after each XOR shift, then undo it
REPRO: python -B run.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, test the degree-four obstruction on every locally admissible eleven-bit kernel
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear maps and arbitrary Boolean readouts

## Fixed design before new labels

The reference is [DeepSeek's study](../I6_GLUING_STRIKE.md) at `c154d1de3930d4c83da50f188d5cbfc71f9beeb6`.
This expansion is a complete finite comparison at full rank eleven.
It includes the original classes and separates them in reporting. No random train/test split.
The locally admissible kernels come from [orbits.cpp](orbits.cpp).
Its sorted text output before scoring has SHA-256
`ae92563a75fb85bd240ad2aed8746f7bc24acb8d207fb8b5fba71b084beccba1`.
Use all 1,195 dimension-five representatives in file order. Use the reference
`tuple_from_kernel` for the register basis and verify the resulting kernel.
Count each orbit once and also give counts weighted by the number of labeled kernels.

1. Compare homogeneous degree four (D4) and unrestricted exact solvability in **both**
   directions. An UNSAT verdict for one and a verified solution for the other
   refutes equivalence. Verify unrestricted results by truth tables on all states
   or a contradiction with even address parity in all five tables and odd target.
   Also test extension to Boolean readouts of degree at most four, retaining lower terms.
2. For every representative record the exact weight-three and weight-four restrictions
   for each of three bases. Start with the reference basis, then separately XOR
   low-byte masks `(3,0,0)` and `(173,86,213)` controlled by bits 8, 9 and 10
   respectively. These are involutions fixing both identity blocks. All addresses
   remain available. Record detection, loss, rescue, union and false positives.
   A verified full solution automatically solves each restriction.
3. Separately revisit the **known** miss `s11_053` in its published basis.
   Sweep identity and all 765 one-control nonzero low-byte masks. Check both
   restrictions and verify the first failing radius of the identity and the
   original mask-3 intervention. This is a sensitivity analysis, excluded from
   the new-case score.
4. Keep any extension to other widths or additional basis families exploratory.
   Stop any generalization at the tested model. Preserve reference sources,
   certificates and original scores. This file is a local protocol, with no
   external timestamp or independent registration.
