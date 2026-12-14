# Can an independent projection check a suspected pairing?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh blind236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes

## Registered question

The [cyclic fault](JOINT235.md) reversed 89 issued answers. On Bob's
side distrust the entire association between columns. Keep Alice's
links and each individual probe pair intact. The second coordinate
retains its own three-prefix readings within each entry. Can Bob
find the true bijection using no Alice data, and can the two readers
orient the catalogue even if that bijection remains unknown?

This tests a finite compatibility filter inspired by
[Jah §7.1 and §9.2](https://arxiv.org/html/2604.09614v1).
The six bijections carry binary possibility. Eliminate a bijection
only through a failed feasibility check. Distinguish a singleton,
a nonempty ambiguity and an empty support. Do not fit a probability
or infer calibrated coverage. No orbit filter is being replicated.

### Rule fixed before generating new observations

Use the measured scalars and assumptions of [235](JOINT235.md).
All readers take one high-setting pair and the three second-coordinate
pairs in each row. Intersect the three nested y intervals. Keep all
six Bob assignments. Also record which frames each assignment permits
by matching to Alice. One new Bob instrument takes one angular pair
per product and returns an unordered list for $z=y+cx$. It has its
own unknown shift of both log readings in each pair. Eight settings
were selected by inspecting approximate leakage and slope on the
model alone. [Ball arithmetic](bound236.py) charges all other split
primes, higher powers, rounding, tail and the 10 ppm error.
Assume exact height and the same branch on repeated observations.

For each instrument and Bob assignment, form all three projected
intervals expanded by its own reading cap. Two assignments can give
the same unordered list in this box model iff their intervals can be
perfectly matched with overlaps. Compute the least over permutations
of the greatest signed interval separation. Prefer the instrument
separating the most of the 15 assignment pairs, then the largest
minimum separation, then the first listed instrument. The choice
uses Bob's two columns alone. **Predict recovery before measuring**
when all 15 are disjoint by this test.

Use the [reader](read236.py) to match the actual unordered list.
Primary scores are recovery of the true links by this one adaptive
instrument and the sign supported by its survivors via Alice's table.
A sign requires unanimous agreement among all feasible joint
explanations. Score the one-instrument sign via Alice's projected
intervals and Bob's new list alone too. Compare with trusting row
positions, allowing all permutations, and every fixed setting, reporting
the best fixed count retrospectively. Also score the first two and all
eight instruments, retaining one common assignment versus intersecting
only the signs. The combined sign intersects the late result with
direct projection signs. Each additional setting costs three pairs.
All eight are generated to compare choices on exactly the same data.

### Evidence and predictions

The Git commit introducing this plan seeds the [producer](panel236.py).
Shuffle the new lists independently and add common shifts per row.
Keep the earlier 96 cyclic faults verbatim for a selected replay.
Use 96 new balanced triples from [235](JOINT235.md) with angular powers
starting at 15000, 48 ordinary triples starting at 15500, and all
220 three-element subsets of twelve reconstructed Picard lifts.
Those subsets reuse six levels. They cannot establish an unseen
spectral law. Label checks use character weights and the separate
even-sector intervals, only after the [blind decisions](blind236.py)
and measurements are committed. Reproducible public seed, no secrecy.

Count each triple once. Check both sign conventions, the nominal
readings and the 9.49 ppm pressure shift of 235. Score assignment
recovery separately from orientation. A lost truth, an empty set
on valid data, a wrong issued sign, or a false advance guarantee
falsifies the corresponding safety claim. Predict at least 60 of
89 old wrong answers corrected by one adaptive setting, no wrong
answers and more unique assignments on fresh balanced triples than
the fixed setting with smallest measurement cap. Report any defeat
by a different fixed choice. Predict no universal advantage for
assignment recovery over direct sign inference. Investigate whether
preserving links across settings changes any decision.

carrier: catalytic_tape
geometry: two unordered coordinates and a third projection of the same three Gaussian products
tape-native loop: shuffle each list independently, keep all compatible assignments, check by new angular readings, restore and grade
repro: bash ../compass_cpu.sh blind236.py --check
hardware dependency: none
