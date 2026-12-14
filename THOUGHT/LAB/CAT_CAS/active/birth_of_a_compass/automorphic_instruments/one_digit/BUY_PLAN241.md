# Can the wave predict when to buy a second probe?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates

### Freeze before the new cosine or gas calculation

Use every numerical candidate in [42,45) from the [locator](levels241.py).
It yielded 11 distinct seeds. Its narrower .005 grid also caught the
last three 240 seeds in the overlap. Neither the overlap nor the
next seed beyond 45 enters the test. The grid is not a census.
The locator used sine residuals and two cutoffs. No new angular
measurement or even solution has been generated.

Repeat [the 240 calculation](HORIZON240.md). Use the normalized
cosine inversion at cutoff 25, grid 26, heights .607 and .677,
radius 1e-7 and precision 224 bits. Use the same odd reconstruction,
angular filters, orientation, radius 68, primary then conjugate
and nominal 10 ppm error allowances. No selection by contrasts.
Preserve the two earlier 32-row pools as recorded. Take triples
in lexicographic order separately on the new 22 rows and on the
86 rows keeping only triples that mix earlier and new. Neither
group is a set of independent trials. Shuffle by the SHA-256 of
this file, group name and zero-based decimal index as in 240.

### Buy 6 only if 7 admits a parity collision

Use the [retrospective rule](select240.py) without access to true
links or reference boxes. Start with just pilot 7. For every possible
y to 7 permutation and x to 7 parity ask whether the same message
can identify two different x to y links. If so buy 6, without using
its order in either message. Retain all feasible assignments at
the existing error widths. Count the triggers even if the actual
message would have worked. Withhold on any unresolved collision.
Report actual ties separately. Record orientation, containment,
rank ties and lost true links. Any lost assignment or misidentification
invalidates the test. A sign tie is reported and withheld separately.

Predict fewer than one purchase of 6 per 100 triples in each group
and zero remaining parity collisions after 6. These are separate
predictions. If the latter fails, keep the unresolved histories and
contrast asking for additional x rank information with purchasing
a further probe. Never count a repair as primary success.

### Forecasts before any fresh angular samples

The parity code fails only when two links differ by a three-cycle
at one and the same y to 7 permutation. In their union, all pairs
of x readings must be able to use a common packet. Use the diameter
of the three x coordinates as a first necessary condition. If
h is Bob's x allowance and R is (y allowance + pilot allowance)
divided by the absolute slope of 7, the measured x span is bounded
by 2(h+R). The clean span can be larger by 2h. Test this full
bound on the independent cosine intervals. Predict that at least
99% of each pool will be certified free of triggers. A single miss
outside the predicted region refutes the implementation or a premise.

Tighten the necessary test using the cycle of three x and three
mixed packet intervals. Separately make a point prediction by using
the midpoints of the cosine rectangles as ideal observations on
both sides, applying the same scalar allowances, with 7 alone.
Treat this point prediction as fallible. Report false warnings and
misses, including the always-no baseline. These rules were motivated
by 240. Freeze the complete lists of predictions before synthesizing
fresh gas readings. The code and the split are public.

### Additional controls

Keep the 9.49 ppm deterministic stress separate. Evaluate it on both
pools. Use both relative signs and all legal assignments. Verify
even rectangles against each actual instrument. Log any numerical
failure before changing calibration, with a common protocol for
every candidate. Extra controls, post hoc refinements and
counterexamples do not replace a failed preregistered prediction.

carrier: catalytic_tape
geometry: feasible catalogues of three rows with two split-prime coordinates
tape-native loop: restore signed observations from the frozen records and compare digests
repro: bash ../compass_cpu.sh verify241.py --check
hardware dependency: none
