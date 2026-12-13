# Can a joint fit recover the weight at 107?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reflect212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This is a secondary diagnostic. All main forecasts are committed.
The anonymous [52nd reading](t212_fifth.json) rejects the shared
error box on packet 31 alone. Its implied 107 estimate is about
$-3.4002\pm0.8285$, inconsistent with the assumed $[-2,2]$.
This is a failure of a compound error model. It cannot identify the
failed assumption. The comparison grids have been running in parallel.
I have not read the values for 101, 103 or 107.

## Freeze before looking up the 107 references

Predict that packet 31 misses by more than .10 at 107 with the
original fifth residual. Test whether that alarm catches all such
errors and whether the unflagged intervals actually cover.

Use the already committed 46-pair fit to set $r$ and starting
values through 89. Restore the eleven public rounded values.
Build every composite through 152 by the Hecke recurrence, and
differentiate it in every prime weight. Estimate all weights from
2 through 151 and a spectral correction together. Add eleven
rounding penalties and independent unit scale penalties only on
the primes beyond 107. Use the primary $3\cdot10^{-14}$ relative
floor with a unit absolute reference, three local linear solves,
column scaling, one fixed kernel and its first derivative.
The penalties are tuning choices. They provide no error certificate.

Compare two arms, an identical 52-pair budget and a nested extension
to 61 pairs. Use the same offsets as the original and then 59 to 75
in steps of two. At offset 75 the turning mode is about
$53\exp(.75)=112.2$, beyond 107. The 52-pair arm stops near 93.7.
Pay for all 61 pairs in the second arm, with no further measured
prime weights. The joint fits use the same indices as the original
through 52 at a slightly refined spectral center.

Predict that the extended fit reduces the maximum absolute error
at 107 against each of the three references compared with both
the fifth residual and the 52-pair joint fit. Aim for .03 everywhere
at 103 and 107, including packet 31. Also report .001 and .10, any
failure of the sign, and how far the inferred first eleven weights
move relative to the input cells. No clipping or reference-based
refitting. Include all admissions. Any refinement is a separate
exploratory result. These extra fits cannot change the first test.

carrier: catalytic_tape
geometry: a nested comparison of two sets of reflection heights
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh reflect212.py --check
hardware dependency: none
