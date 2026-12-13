# Can an obstruction first appear at any group size?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 measure the cost of hiding the wiring when ambiguous comparisons form cycles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

Keep the [stock study](../calibration_stock/README.md) rules. The target
has two private settings per family. A reliable calibration answer tests
a frequency class for one named pair. In deployment each purchased copy
answers one binary predicate of its local letter. At most f copies lie.
Compare robust recovery as wirings change (S) with correct recovery and
identical transcripts across fixed wirings for the same target and faults
(E). Minimize installed copies, allowing any placement after calibration.
No time limit on replies beyond purchased stock.

## Proposed family and prediction

For a loopless directed graph on r >= 3 vertices let n be the first
power of two at least 4r. Within a perfect n-family tree name observers
A_i = i, B_i = r+i. Leave all other families uncalibrated. At B_i ask
whether A_j gives a letter of size 2 or 8. Require yes on the diagonal
and no for every off-diagonal pair except arrows i -> j. Leave those
arrows untested. All consistent injections onto leaf addresses remain
possible. Every statement concerns this branch of calibration.

Call a family low if it gets just 2f+1 copies. Predict these exact
minimum inventories for every f >= 0.

* S saves one copy from n(2f+2) per vertex in a largest induced subset
  with no reciprocal arrows.
* E saves one per vertex in a largest induced acyclic subset.

The stronger prediction is that every nonempty subset on either side
can be kept low with one spare elsewhere exactly under its respective
test. Any pair involving an unnamed family or straddling the two sides
should conflict. A directed ring should fail E for the whole side
while every proper subset passes, regardless of the ring's size.
Calibrating the missing B_0,A_1 bit should suffice for the original S
placement on that ring under E for either answer. This last control
tests feasibility at fixed stock only.

## Attempts to falsify

1. Exhibit legal addresses. Prove lower bounds from actual overlapping
   letters in compatible wirings. Never infer impossibility from a policy
   search failure. Try to certify the general lower argument in Lean
   through FormalGen, recording which premises are checked separately.
2. For upper bounds use only the calibration constraints, including
   unobserved possibilities. Replay every branch under switching. Check
   every target with no error and with each single faulty copy, including
   unused copies. Check path uniqueness for E. State separately what
   carries over to arbitrary f.
3. Exhaust all labeled loopless directed graphs at r = 3 and 4, including
   reciprocal arrows. Check every nonempty subset on both sides and
   all outside pairs. Compare predictions to certificates computed from
   the letter supports. Stop and report any disagreement.
4. Extend rings through r = 12. Test each single deletion on both sides
   and the two answers to the extra bit. Check two dense cases at r = 7
   and 11 with i -> j when j-i is a nonzero square modulo r. Compare
   to all arrows pointing from smaller to larger indices at the same r.
5. Keep the programs and anonymous chart observations on the catalytic
   tape. Record digests, restoration and the difference between witness
   samples for the lower bound and the overestimate for the upper bound.

This is a constructive test on synthetic panels. It makes no claim of
a globally optimal calibration tree, a physical measurement or a cost
law for arbitrary calibration patterns.

carrier: catalytic_tape
geometry: directed ambiguity between families and the cost of identical transcripts
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
