# Study 266. Can one perturbation be repaired for any schedule?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Earlier proof](STUDY265.md) / [Analytic setup](BASIS264.md) /
[Residue series](DUAL263.md)

## Replace the search over schedules by additive corrections

The current bracket is eight through 102 for the diameter of
the two-root midpoint, in the finite known double-zero control.
Keep the exact model of Study 265, the 76 levels, .03 per weight,
10,240 candidate times, constant unknown log gain and the
62.025793 millionths target. No data or band additions.
This is an offline proof using no hidden measurements or answers.

Round the real tangent rows to denominator 1e8 and append
a unit gain column. Use the .99999 signed cap a and the same
log and rounding guard. Round a midpoint objective c to
denominator 1e8 too, with zero gain component. Normalize as
in prices264.py. First use angle 3 pi / 256. Take B=.4386.
Before any interpretation as a nonlinear obstruction, verify
uniformly for antipodal waves that c.v > B forces separation
even after coordinate rounding and every odd nonlinear term.
Even terms cancel. A failed bound voids the application.

Find an initial vector z with box radius t on the prime
coordinates. For every signed row sA_j it may have excess
e_j = max(0,sA_j z - a t). We have available a collection of
safe vectors y in the unit prime box with |Ay| <= a on the
whole grid and B-c.y positive. For each excess permit the
largest correction capacity

    U_j = max_y (a - s A_j y)/(B - c.y).

Require e_j <= U_j. For any list of visits, at most one
sign per site has excess. For each such site add a maximizing
y divided by B-c.y to z, increasing the radius by 1/(B-c.y).
That signed row now fits. All other rows gain nonnegative
slack from the same correction. Divide by the final radius.
Every correction spends exactly one unit of c.z - B t. If
that initial budget exceeds an integer n, *every* n-site
list admits a perturbation passing its tests and exceeding
the displacement threshold. This supplies actual opposing
waves on the common path. The correction vectors can differ
from site to site. A proof for all lists needs no LP optimality.

## Protocol

Start with y=0 and with the full-grid optimizer for c, both
rounded and checked. Search for the most expensive initial
vector by an LP with the above signed allowances. Let its
dual contact weights prioritize sites to improve. Propose
further safe vectors by maximizing slack per unit of objective
loss for a chosen signed row, by fractional programming in
homogeneous coordinates. One LP proposes one vector. Update
both signs at every site using that vector. Check a rounded
version of every saved budget on the integer data.

Run in batches, initially 16 and at most 64 site objectives.
Match the number of attempts with a uniform signed-site
control, seed 266017. Retain the weak starting values, all
refusals, solver issues and progress. No access to live
measurement packets. Seal proposals before a separate replay
checks every inequality and the uniform nonlinear bound.
Predict feedback beats uniform sampling and the strongest
certificate forces at least nine visits. A weaker bound is
evidence about this construction alone. Preserve any failure
and register changes separately. No implication for a point
radius or for other instruments.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh audit266.py --check
hardware dependency: none
