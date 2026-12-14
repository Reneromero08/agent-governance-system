# Can the even wave predict where the gas loses a link?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings

### Before any new coefficients or gas readings

Freeze [the 16 candidates](levels240.json) between 37 and 42.
The [scan](levels240.py) uses a .005 step and includes an overlap
from 36 to 37 as a diagnostic only. The residual threshold stays
at 1e-8. The original 128-bit Bessel evaluation failed at the
high end. We increased ball precision and interpolation order,
checking two resolutions before accepting the spectral positions.
Neither a complete census nor existence of any eigenform is assumed.

Run the [cosine solver](companion240.py) first, independently of
the sine reconstruction given the common spectral positions. Use
the corrected 239 grid and 224 bits to evaluate the even-sector
enclosures at radius 1e-7. No pruning of difficult candidates.
Predictions using those intervals must be committed before new
angular readings are generated. Bob never sees the intervals.

### New instrument prediction

Keep the 239 paired Alice, split Bob, filters, 10 ppm model and free
scalar support, including both relative orientations. Keep mixed
probes 0,5 as the original arm. The x recorder sends (0,1,2,3,3,0)
at the lexicographic index of the x to first mixed permutation and the
y recorder sends the y to first mixed permutation. Predict that
the [four-by-six table](TRANSFER239.md) will again separate every
rival on the *new* 4,960 triples in the nominal arm. Count failures
of guarantees and failures on actual messages separately. Also check
all triples with some old and some new lifts on 0,5 as a separate
challenge. Old means the 32 lifts from 239. Report their results
separately. New and mixed triples share rows.

A separate question gives Bob's decoder the complete y record
(both y to mixed permutations) and nothing from the x recorder.
Can we improve this channel by choosing slopes first? For scalar
half-widths E and slopes c, treat y as slope 0 and take the minimum

$$R=\min_{j<k}(E_j+E_k)/|c_j-c_k|.$$

Choose the two-probe design minimizing R among all 28 pairs,
ordering the larger absolute slope first. This picks 7,6. Compare
also 7 by itself with one y permutation. Measure the actual y-record
ambiguity and the four-by-six code on 7,6 on exactly the same new
lifts. Keep the query and message costs separate. Extra bank
measurements are withheld from each decoder.

**Forecasts.** On the new triples, at nominal readings, 7,6 will
reduce the number of actual full-y ambiguities relative to 0,5.
The minimum-R rule forecasts a sufficient protection threshold
D = 2(h+R), with h the x half-width. In the independent real scalar
model predict a sharp threshold for 7,6 and for 7 alone even with
Alice, subject to room to move in the latent box. Classify each
pair before sampling using the even-sector intervals, and count
triples guaranteed safe, potentially ambiguous and unresolved
at the threshold. Predict that at least 80 percent of new triples
will be guaranteed safe by 7,6. No ambiguous actual full-y message
may appear in the guaranteed set. The bound addresses every
allowed scalar error. No assertion that these errors can be realized
by the finite wave reconstructions.

### Searching for genuine three-way ambiguity

With the actual y record held fixed, repeat the two-row test of 239.
Derive an exact pair criterion when Alice is absent and the possible
x values per y packet form intervals. Examine whether the converse
survives Alice's paired constraints and unknown orientation. For any
unflagged failures distinguish a three-cycle, reassignment of Alice,
and a change of sign. Search all the new and mixed triples above.
A pair test warning must always be accompanied by a full ambiguity.
Do not claim a general converse from the absence of misses.

Use the SHA-256 of this file as the public shuffle seed. Use both
lifts in increasing level order, primary first. List new-only triples
and mixed triples in separate lexicographic orders, old lifts first
in the combined pool. Use the 239 hiding algorithm with the group
name and decimal triple index. Keep nominal grading primary, with
the previous 9.49 ppm stress separately for the new triples.
Cross-check reference containment and true matchings. A lost true
assignment, any released wrong link, tied ranks or failed numerical
reference invalidates the corresponding check. Log protocol or
calibration changes with original failures. This is procedural
separation with public code and no independence among recombinations.

carrier: catalytic_tape
geometry: feasible catalogues of three rows with two split-prime coordinates
tape-native loop: restore signed observations from the frozen records and compare digests
repro: bash ../compass_cpu.sh verify240.py --check
hardware dependency: none
