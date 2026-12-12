# Independent instruments across two representations

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Register before simulating

The last Compass experiment gave both observers a clocked program
language. Drop that language, including the masks, teacher, feedback
categories, binary search, shared preparations and button numbering.
Ask whether two observers can construct the same single stable bit
from unrelated sensor arrays. Both know which two readings repeat a
preparation and which precedes which in a transition. Both seek a
nontrivial distinction that persists. Neither sees the other, the old
token, a state identifier, the planted coordinates or their rates.
This is a designed calibration with a privileged slow mode. It tests
agreement conditional on common dynamics and an objective.

## Observers

- A receives eight anonymous binary taps. Every tap mixes data with
  borrowed bits by a random invertible affine map over the binary field.
  Learn repeat-invariant parity checks and retain a basis. Search
  balanced Boolean functions of those checks for the lowest empirical
  transition disagreement. Try parity alone and parity plus all two-way
  products. Use the same observations for both. Break ties by local
  coefficient order. Balance uses distinct observed stable codes.
- B receives twenty continuous readings. Mix a separate indicator for
  each state and four borrowed signs through a dense real matrix.
  Identify directions insensitive to repeat differences by singular
  value decomposition. Whiten centered observations and minimize
  mean squared change at unit variance by a second singular vector
  calculation. Threshold the resulting scalar at its training mean.
  Use relative singular value cutoff 1e-9. B receives no Boolean
  circuit candidates or alignment to A. A receives no real vectors.
- Use separate Python modules with no cross-imports and independent
  examples. Each final instrument consumes one vector. No repeat set or
  adaptation at evaluation. Equal example counts do not equalize sensor
  capacity or computation. These are implemented learners with supplied
  inductive biases.

## Worlds

For four-bit x the old sensor reports all six pair parities as one
opaque token, identifying x with x XOR 15. Build a random invertible
four-row matrix of odd-weight binary rows. Let z be its product with
x, with bits indexed from zero. In the linear world use z as the latent
coordinates. In the quadratic world complement all four z bits if
(z0 XOR z1) AND (z2 XOR z3). In the cubic world complement them if
(z0 XOR z1) AND (z0 XOR z2) AND (z0 XOR z3). Each transformation is
invertible and preserves opposite pairs. Level refers to the degree
of the slow bit in A's data coordinates.

Draw a uniform starting state for each transition. Flip the four
latent coordinates independently with probabilities .04, .15, .27
and .40. The slow bit is latent coordinate zero. Use 32 paired seeds
for each world. Use seed 910000 + 100*i for replicate i from 0 to 31,
with independent streams for the world, sensors and examples. Use
4,096 transitions per observer with paired repeats at each endpoint.
Also fit on the first 64 and 512 transitions in the three open worlds.
For each observer the two repeated readings use distinct random draws
from the five starting loans given by a separate random four-bit offset
XOR zero or any single bit. Hold the other eleven loan values out.
No shared example order or sensor coordinates. Full training can
include every data state. The generalization test concerns new loans,
independent transition samples and single-reading deployment.

## Scoring and controls

Freeze both instruments before unblinding. Enumerate all 16 states and
all 16 loans per observer. Require a stable output for every loan and
16 distinct signatures together with the old sensor. A stronger score
requires identical state partitions up to one global complement and
two valid instruments. Score recovery of the planted slow bit separately.
Report conditional agreement on all successful pairs. Compare with
the exact coincidence probability for two independent uniform valid
cuts up to reversal. Count how many cuts the respective languages
allow. Track a literal XOR coefficient or loading vector only locally.
Check input and phase tape restoration byte for byte and by SHA-256.

1. Predict at least 30/32 strong agreements in the linear world for both
   versions of A against B at 4,096. In the quadratic world predict at
   least 30/32 for augmented A and zero recovery of the slow bit for
   parity-only A. Predict zero slow-bit recovery for either A in the
   cubic world and at least 30/32 for B in each of the three worlds.
   Do not count a different sufficient bit as agreement.
2. In the linear world use a matched control replacing every B state
   by the conjugate of swapping latent axes zero and one. This preserves
   the empirical transition spectrum by permutation. Fit B again.
   Predict at least 30/32 jointly valid pairs and at most two exact
   agreements with augmented A. Also compare to a control where B's
   transition endpoints are independently re-paired by permutation
   without changing either endpoint population.
3. In a separate tied world give all four flips probability .16 with
   linear encoding. Predict less agreement than in the separated linear
   world. On a sealed linear control fold each x with its opposite
   before both sensors. Predict no successful separation by any method.
4. Check the finite task by exhaustive cut counts, exact population
   transition costs and independent scalar tests. Verify the core
   identities in Lean and link the numerical replay with FormalGen.
   Keep any extra analyses separate from these predictions. No changes
   to the existing dependency graph or earlier experiments.

## Next step

carrier: catalytic_tape
geometry: opposition, Boolean cuts and continuous temporal modes
tape-native loop: borrow, disturb, sense, uncompute, restore, verify and fit
repro: python3 -B run.py --check
hardware dependency: none
