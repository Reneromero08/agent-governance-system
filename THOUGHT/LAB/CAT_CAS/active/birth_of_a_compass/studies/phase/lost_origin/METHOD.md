# What a reset removes

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset

## The old sensor can raise an alarm

Write S for the two replies at the same site, D at distinct sites,
and I at independent sites on separate words. Each word has exactly
eight high positions. Given **any** word, a uniform site has hit rate
(8 × 30 + 14 × 2)/(22 × 67) = 2/11. This remains true after seeing
the named response. A new uniform origin on the shared word therefore
gives exactly I for every admissible comparison. At a fixed chart the
old laws in order 00, 01, 10, 11 are

```text
S = (105153, 16050, 16050, 10884) / 148137
D = ( 98881, 22322, 22322,  4612) / 148137
I = (    81,    18,    18,     4) / 121
```

For the old sensor, even adaptive sequences have identical distributions
under R and I. Condition on the private random seed of the controller.
After every common prefix it makes the same choice and both laws give
the same probability for its next reply. Induction covers early stops.
The simulation couples the two paths exactly. Draw independent X,Y
and choose a site of X uniformly among positions with Y's first bit.
Given X each site is selected with probability 1/22. Thus the same
reply genuinely represents either failure.

For detecting change at a fixed known chart, the zero-delay self-pair
can simulate any other comparison. Keep the first reply. Given the second
reply y, replace it by an independent draw with hit probability (4−y)/21.
This takes S to D while fixing I. The simulation of an arbitrary query
would need to know which sites coincide. The self-pair itself works
for every chart with no such knowledge.

At block k let L be the product of I/S over its sixteen observations.
Start with R₀ = 0 and put Rₖ = (1 + Rₖ₋₁)L. Here the subscripted R
is a sum of likelihood ratios. The uniform mixture density relative
to the healthy path law is (128 − k + Rₖ)/128. The 128 − k future
change times still have ratio one. Use integers and test at block ends.

For any two normalized finite path laws P,Q, take all first-stop
prefixes where Q ≥ 100 P. They are disjoint events including every
possible continuation. Summing gives 100 P(stop) ≤ Q(stop) ≤ 1.
Use this once for the alarm with Q the mixture. It also bounds the
chance of an early stop for any fixed onset. Apply it twice to fresh
diagnostic trials, once in each direction. Under either specified
failure the probability of a wrong diagnosis is at most 1%,
unconditional on deciding. This bound says nothing about the miss rate
or a third failure. Fresh independent diagnostic data allow the same
bound conditional on a timely alarm.

## Four readings are necessary and sufficient for a difference in law

In one trial let the named reader see X. In blind coordinates a uniform
shift of X is still a uniform eight-subset, independent of the shift.
With one distinct blind position its type is independent of the entire
named word. Conversely, in blind coordinates one named position is
uniform and independent of the entire blind word in the same sense.
Repeated measurements of that one site share its latent type, under
both laws. Sensor noise is independent conditional on the types.

For any fixed leaf of an adaptive measurement tree its probability
is computed by fixing the queries along the path. If one lane uses
at most one distinct site on that path, the probability equals its
independent-word probability. Every leaf of depth at most three has
this property. This argument requires a single unknown shift for all
blind queries in the trial, no information about absolute landing,
and a translation-invariant prior of fixed weight.

Now read two distinct sites on each lane. For j fixed sites let
pⱼ = choose(22−j, 8−j)/choose(22, 8) be their probability of all being
high. If t of the 22 moving pairs overlap both fixed endpoints, then
4−2t overlap one and 18+t miss both. The probability of four latent
highs under R exceeds its independent value p₂² by

```text
[t p₂ + (4−2t) p₃ + (18+t) p₄] / 22 − p₂²
= (t − 2/21) (p₂ − 2p₃ + p₄) / 22.
```

The two-tick test with A0,A1 has t = 1 in either direction.
All lower moments cancel, so each observed cell differs by this
quantity times (28/67)⁴ with sign positive for an even number of hits
and negative for odd. Total variation is eight times its magnitude.
The [census](minimum.json) enumerates all words and origins for t = 0,1,2.
The third case uses antipodal pairs. Four readings distinguish the laws.
Every finite noisy history still has positive probability under both.

## Next step

carrier: catalytic_tape
geometry: cyclic words and their classes under rotations and reflections
tape-native loop: borrow, shift by pi, extract paid readings, reverse and verify
repro: python3 -B run_origin.py check
hardware dependency: none
