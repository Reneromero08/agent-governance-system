# Separate check of search endpoints

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states

This is a diagnostic prompted by the frozen [blind estimates](fits.json)
at `54b92dc4`. The new panel has three arithmetic fits failing the usual
1e-6 reflection check. Their anonymous positions 14, 24 and 25 (zero
based) fit r near 22.51, 9.69 and 16.62. All 469 earlier fits pass.
The largest discrepancy in the direct 64-mode Bessel check is .003551
or less, at position 24. We have not matched any waves, scored fourths
or compared the estimates with the hidden answers. Keep the registered
predictions and budget unchanged.

The inherited [grid search](../hardening/instruments.py) refines only
interior local minima. At each endpoint it compares the value on the
grid. It can miss a minimum lying inside the last half-step at either
end. This was a risk of extending the scan of states right up to 180.
Test this explanation on the inputs alone, with no change to the
range or uniform grid. If either original defect is above 1e-6,
minimize the same objective over **both** endpoint cells [8, 8.25]
and [179.75, 180]. Choose the lowest training defect of the two new
candidates and the original. Run this rule on every row with no band
argument. Keep the registered p37 placement. Predict all three failed
checks recover and that the three estimates meet the .01 criterion.
Report matches after rematching the entire band. Seal the alternative
before revealing answers. Score apart from the main prediction.

The 64-mode direct check truncates the same series much earlier at
low fitted r since y = r / (2 pi 37) becomes small. Independently
check the original and new flagged cases with the full 512 terms,
a longer integration interval and two meshes. The original estimates
remain fixed even if this check disagrees. No rescoring of the
registered coefficients with this alternative computation.

carrier: catalytic_tape
geometry: paired heights at a predicted Bessel turning point
tape-native loop: borrow, restore, fit on eleven weights, match three zeros, verify the fourth
repro: python3 -B score.py --check
hardware dependency: none
