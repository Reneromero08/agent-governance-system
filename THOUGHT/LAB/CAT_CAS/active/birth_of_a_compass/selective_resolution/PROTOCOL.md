# Selective Resolution

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check --table /path/to/s16.txt
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide which prime exponents an observer needs to resolve
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact arithmetic in a supplied observation model

## What was known before this run

The [earlier experiment](../radical_readout/README.md) used four and five
primes. An exploratory sweep already found eight doublets at cap two
through sixteen primes. The exact exponent of 2 split all eight. This
panel is known. Freeze the following cost comparison and fault test before
running the new policies. Do not use catalogue uniqueness to decode.

## Mathematical claims

Use positive coprime sums a + b = c with a ≤ b. The public observations
tell for each prime and term whether its power of order i divides the
term for all i through a positive cap k. The support is complete.
An exact query gives all levels for one prime, equivalently its exponent
in the product since the occupied term is already known.

1. For every positive k and any two distinct primes, construct two
   normalized sums with different c, equal capped readings and equal
   exact readings away from the two primes. Include existence of the
   requisite powers in the proof.
2. Over all normalized sums with unrestricted finite prime support, a
   fixed set of exact channels separates every pair precisely when at
   most one prime is omitted. This quantifier ranges over all supports.
3. Query every saturated coordinate of two terms, skipping a term
   with the most saturated primes. Prove recovery and the upper bound
   r minus the maximum number of saturated coordinates in one term.
   An exact integer query can cost multiple bits.

## Empirical test

Use all normalized rows of [the published S-unit table](https://bmatschke.github.io/solving-classical-diophantine-equations/s-unit-equation/solutions_2_3_5_7_11_13_17_19_23_29_31_37_41_43_47_53.txt)
with primes through 53. Verify its SHA-256
`80f3cd4e2535285f9a5c5811d9646b60523f7caef6fb0506202af761a743da98`,
arithmetic, distinct rows and nested counts. Repeat the collision census.
Input at cap two is the ordered support and clipped exponents. Never
pass the hidden equation, table index or possible alternatives to a
policy. Choose the first largest term by saturated count, breaking ties
in a,b,c order. Compare against the following controls.

- Uniformly acquire all saturated exponents exactly.
- Query saturated primes in ascending, descending and seeded random
  order, stopping as soon as two terms are determined. Seed 538090.
- Use only the exact 2 channel beyond the public readings, abstaining
  when fewer than two terms are known. Separately measure its ability
  to split the eight known pairs.

Count exact requests and positive-integer Elias gamma reply bits for
e minus k plus one. Report the common observation cost separately.
Predict complete recovery using the selective policy, minimal queries
among the tested policies that always complete two terms and a strict
total saving versus uniform. No optimal bit cost claim. Replay with
unrequested readings unavailable. Generate additional collisions from
the construction, including odd primes, and test the same rules.

## Fault control

On constructed pairs silently replace one differing exact response by
its twin's reading. Score identity separately from diagnosis. Compare a
lone read, a cross-check on an independently calibrated copy, and a
common fault affecting the copies together. A disagreement is evidence
of instrument trouble. Agreement alone cannot certify a symmetry.
Check the earlier [broken bank](../diagnosing_ambiguity/README.md)
against a healthy ordinary measurement on known preparations. Count
abstentions and wrong explanations even when identification succeeds.

carrier: catalytic_tape
geometry: capped prime powers and sum constraints on ordered coprime triples
tape-native loop: borrow, restore, expose clipped levels, buy, reconstruct and audit
repro: python3 -B run.py --check --table /path/to/s16.txt
hardware dependency: none
