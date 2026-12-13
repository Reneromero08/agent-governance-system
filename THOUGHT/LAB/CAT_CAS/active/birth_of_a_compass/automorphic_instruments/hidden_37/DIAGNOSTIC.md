# Separate diagnostic for contamination from the next modes

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states

The main [prediction](PROTOCOL.md) is fixed. This diagnostic was added
during the blind calculation, before unsealing or scoring any 37
estimates. The gap from 37 to 41 is smaller than the gap from 31
to 37. Near the turning point of 37 a contribution from 41 could
remain appreciable. This suggests a source of error even if the
original prediction passes.

At fixed estimated r, compute each mode directly in the radial
Bessel sum. Let Dp denote the even profile per unit of prime weight
p at the nine paired sites. If the true even part vanishes and the
only omitted term were at 41, an unclipped least-squares fit at 37
would absorb a signed error of

    a41 * dot(D37, D41) / dot(D37, D37).

Compute the factor without looking at a41. Also compute the
analogous factor for 43. After unblinding, compare actual signed
errors with the contributions from 41 alone and from both, separately
for the registered p37 placement and its two offsets. Use the
published or second-grid weights only for this explanatory check.
Report correspondence and residual mean absolute errors on all
rows, including clipping. Do not correct the estimates, change the
registered locations or score a new rule. Predict greater typical
41 contribution at the outward than at the inward offset, and
reduced mean absolute residual at p37 after accounting for 41.
Radius error, rounded inputs, higher omitted modes and clipping
can prevent exact correspondence.

carrier: catalytic_tape
geometry: paired heights at a predicted Bessel turning point
tape-native loop: borrow, restore, fit on eleven weights, match three zeros, verify the fourth
repro: python3 -B score.py --check
hardware dependency: none
