# E2 · Can a second lattice explain the broken prime rule?

Research-Gate: diagnostic exact identities and one bounded counterexample search, no optimization.

- carrier: software_orbit
- geometry: the three sublattices of index two and the arithmetic of their intersections
- tape-native loop: carry every candidate coefficient vector and check all components before identifying a mode
- repro: bash replay.sh
- hardware dependency: none

The investigator and a Sol reviewer identified the class-number-three mechanism at discriminant −23. This is a reconstruction of the mathematics, not blind discovery. The input is the selected quadratic form, so discriminant and the split-prime representation are supplied here. The task is to generate all required companions without a class table and decide when they are insufficient.

Use $Q_c$ for $c=6,12,18,58$. Generate primitive index-two restrictions and the neighbors obtained by dividing the two even restrictions by two. Follow all reached classes modulo orientation. The stopping test alone may enumerate all reduced forms of that discriminant. Predict closure in the first three and a missing orbit at −231. If incomplete, refuse a full eigenbasis claim. Freeze the predictions for all powers of 2 through 256 before querying any coefficient. For −23 the nonconstant mode should have local eigenvalue −1 and transferred coefficients 0, 1, −1 at 2, 4, 8.

Independently enumerate the original and transferred series through 256. Check every index. For a complete orbit use the exact regular action on polynomials in the generated matrix, no floating eigensolver. Require coprime multiplicativity of every simultaneous channel and the full transfer law, and compare with the simplest direct raw principal series. Remove one neighbor edge and require a failed prediction. Measure degree, cases and arithmetic checks. No parameter tuning. The controls and the geometry are investigator-designed. Scope is this split-prime family only.
