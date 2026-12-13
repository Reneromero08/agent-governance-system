# Can one additional prime break a passing gas prediction?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bracket212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## A follow-up after scoring the placement experiment

The [point comparison](t212_shift_grade.json) shows four successes
through 131 and three through 139 with central reference weights.
That drop spans two primes. It does not tell us whether an individual
step forces a pass to become a failure across finite uncertainty
intervals. Test all adjacent steps in the ten cutoffs from 109
to 163. I expect at least one such forced reversal, and at least
one forced gain, using the reference intervals. This test is
retrospective on the same 35 states.

For every coefficient use the smallest interval containing all
its references, widened on each side by $5\times 10^{-7}$. For
a second family include the widest 61-pair forecast before
widening. For each real and imaginary part of a gas target take
the hull of both direct meshes plus $10^{-7}$ on each side.
Apply the previous [integer interval method](gas_boxes208.py)
to the product normalized at 2.5. A pass needs every one of
seven upper bounds strictly below $10^{-5}$ relative error.
One lower bound reaching $10^{-5}$ forces failure. Record
every unresolved comparison. A reversal must hold for every
choice of weights and targets in the stated boxes with the
common prefix and target shared across both cutoffs.

Use the same ten lengths in a separate stopping test. The
stopping rule sees only the frozen 108 placement weights and
the seven ratios computed by the wave route from the eleven
public weights. Choose the earliest length minimizing maximum
relative error against the wave estimate. This costs all ten
product evaluations, the wide fit and the wave calculation.
Compare the chosen product to the two direct meshes. Compare
with always taking the last product, the best common fixed
length, and an oracle allowed to select separately for each
packet. I predict the rule will beat the best common length.
The wave already solves this gas task on these packets. This
is a test of its use as a guide to finite products. All
outcomes are exploratory and require fresh states for transfer.

Finally, report the 27 disagreements between the local linear
radius and at least one coefficient comparison, including which
comparisons were inside. No reference is designated ground
truth at that precision.

carrier: catalytic_tape
geometry: nested prime cutoffs and seven normalized observables
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh bracket212.py --check
hardware dependency: none
