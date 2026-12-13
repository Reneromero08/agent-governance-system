# Does placement beat more equations?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B placement202.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Follow-up after [the 53 result](t202_score53.json). This is an
ablation on a known panel. All 31 states, the score of 29 versus
46 pairs and the reference values are available. The control and
one-pair answers have not been computed yet. Keep the primary
result unchanged.

Use the same six unknowns and 29 pairs as [the withheld
test](TAIL202.md). The extra 17 there were centered at
$\log(2\pi\,47/r)$. For a same-count control, interleave 17 pairs
with the original outer 17, adding .005 to every log height.
Change no weights, tolerances, derivative, anchor, numerical
floor, linearization point or tape reading.

Also add just one pair, separately for every candidate in these
two sets of 17. Compare fixed outermost sites in each set. For a
choice among all 34 use the lowest nominal standard deviation at
53 after adding the candidate. Break ties by original order with
the interleaved set first. Count all 34 candidate kernel pairs
for planning. The two fixed rules need only one additional pair.
Retain every signed forecast and all modeled scales. A choice
uses the design and nuisance matrices. No observed discrepancy
or reference value can enter the choice.

Predict on each grid that the interleaved 46 pairs miss .001
in more than half of cases, the chosen thirtieth pair succeeds
in at least half, it lowers MSE at least tenfold relative to the
interleaved 46, and it comes from the shifted set on every packet.
Test the stronger conjecture that a fixed largest shifted height
also passes everywhere. Report counterexamples and verify the
recomputed 29 and shifted 46 against their committed outputs.
For the new equations only, score on the two existing grids.

carrier: catalytic_tape
geometry: value of an extra equation at equal and unequal sampling costs
tape-native loop: borrow, restore, compare fixed and adaptive sites, score the same held-out coefficient
repro: python3 -B placement202.py score --check
hardware dependency: none
