# Prospective transfer of readers 27 and 28

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions

Use four possible sensor rules on one fixed nonempty subset, with
up to two wrong readings. The buyer receives no sensor identity,
hidden subset or fault plan. On each raw device pay for the same
distinct opening and at most four further queries. The first two
blocks are the coordinate families derived by reader 28. In the
three-block condition the device owner adds n random masks.
The owner shuffles the full opening. No additional training.

* **Small.** 384 fresh devices at sizes 7 through 10, three blocks.
  Follow [the earlier law trial](LAW_GROWTH.md). Count actual correct
  claims, new sensor resolutions and paid follow-ups. Test against
  reader 26 with and without its capacity fallback, fixed probes,
  delaying and removing the new bound, and both draw controls. Verify
  all paths for the generator and its four matched controls. Credit
  transfer if all families agree with enumeration, at least 154 of
  192 new-sensor devices resolve and the actual total exceeds both
  variants of reader 26. Report any loss to any other comparator.
* **Wide.** For each size 16, 32, 64 and 128 use 48 new devices
  with each of two and three opening blocks. Shared seeds across
  lengths, potentially different faults, no pooling as independent
  draws. Compare with the two ablations and six complete draws.
  Require agreement on the entire post-opening family with an
  independent calculation using raw readings and support counts.
  Require exact final posteriors on every paid path, at most 6n
  scored extensions and at most six completed proposals per decision.
  Test whether resolution holds above 50% at each size separately
  for each opening. No universal strategy score on the large sizes.

No false claim or failed tape restoration is acceptable. Pending
worlds survive in the receipts with the actual follow-ups and final
family digests. Empty answers are explicit refusals. The wide test
never constructs the full space of questions or hidden subsets.
The candidate budget 4(1+n+n(n-1)/2) includes empty set attempts.
An implementation groups singleton and complement predictions by
membership and cardinality. Its extra comparisons are measured
separately. The proof covers the decoder implication. The arithmetic,
packing and scheduling code are subject to empirical checks.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_inverse.py check
hardware dependency: none
