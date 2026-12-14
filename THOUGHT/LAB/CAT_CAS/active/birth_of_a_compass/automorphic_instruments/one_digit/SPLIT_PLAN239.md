# Can separate recorders close the remaining gap?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings

[First registration](TRANSFER_PLAN239.md) 911abe6e8, lower eight
candidates only. The original prediction failed. The complete y rank
record leaves the same 28 ties as the compressed record on these 560
triples. Two triples admit all six x to y permutations. A single bit
of their direct parity resolves every other case. This is development
evidence for the following **additional** test. Keep the original
challenge intact on the upper eight candidates.

### Reference correction

On the first candidate the registered cosine system had numerical
rank 264 out of 265 at the frozen tolerance. No coefficient was accepted
from it. The [independent grader](cosine239.py) replays that failure.
Raise the midpoint grid from 23 to 26, one beyond the cutoff, in both
blocks. Keep the radius, cutoff, heights, solver, rank threshold,
channels, spectral levels, measured lists, projection bounds and all
decisions unchanged. The reference is a check on every box and supplies
no inputs to the encoder or decoder. The first block passed after this
change. This is a revised calibration, not an original grid success.

### Two recorders with a common ordering

Give each recorder the order of the first mixed column (position 0).
One knows the x links to that column, the other knows the y links.
Neither has the direct matching. Transmit a bit from the x recorder,
the parity of its permutation to position 0. From the y recorder send
the full permutation to position 0, six symbols. This is 12 possible
message pairs. It is equivalent to parity of the link together with
the full first y permutation. No sign convention or feedback is sent.

In lower triples 74 and 156 a common observation permits a rectangle of
two x inputs by all six y inputs, even when we supply both mixed ranks
to each recorder. Holding either input fixed requires distinguishing
every input on the other side. The rule succeeds in all 560 cases
on the lower block, meeting the product bound.

**Prediction before constructing any upper readings.** The same rule
will distinguish every rival link on the upper block, nominal forward.
As controls repeat the frame and stress variants. Score the original
code and all direct and full-record controls separately. Keep failures.

### A cheap sufficient test

Drop Alice and the other mixed list, then fix the y matching to one
mixed list. Make a bipartite graph between the x and y packets by
testing their rectangles against the assigned mixed strip. Fail the
cheap test if two perfect matchings of the same parity are possible
for any assignment. With three rows this happens exactly for a cycle
through all six vertices. The test was sufficient on 552 lower triples
for position 0 and 558 for position 5. Predict at least 90 percent
coverage for position 0 on the upper block. Compare 5 and 0 without
changing the primary encoder. Full-support scoring still uses the two
lists and Alice. This diagnostic gives no orientation guarantee.

carrier: catalytic_tape
geometry: feasible catalogues of three rows with two split-prime coordinates
tape-native loop: restore signed observations from the frozen records and compare digests
repro: bash ../compass_cpu.sh verify239.py --check
hardware dependency: none
