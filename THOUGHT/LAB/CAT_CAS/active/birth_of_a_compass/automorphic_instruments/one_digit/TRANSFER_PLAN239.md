# Does a three-symbol record preserve unfamiliar Picard associations?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings

### Fixed population and order

Before producing any angular data we found 16 candidate G levels above
the previous pilot and six levels. [Locator](scan239.py) and [list](scan239.json)
are part of the registration. We inspected the spectral positions and fit
diagnostics only. The scan recovered the last three entries of the G column
of [Aurich, Steiner and Then, table 1](https://arxiv.org/pdf/gr-qc/0404020#page=18).
Use every minimum accepted by the scan above 27.2 through 37. These are
numerical candidates. The scan may miss levels and proves no existence.

Use the first eight in increasing order for the first challenge. Freeze its
evidence and any proposed replacement before synthesizing the last eight.
In each block take both conjugate Hecke lifts per level, primary first.
Form all 560 triples of the 16 lifts in lexicographic order. No cross-block
triples in the main test. These subsets overlap heavily. As levels arrive
within a block reveal triples in order of their largest level, then by
index. Count a level and its conjugate as one arrival.

### What can be transmitted

Keep [the 238 rule](colour238.py), 10 ppm allowances, the same instruments,
mixed positions 0 and 5, integer rounding, x, y and two mixed columns
shuffled separately. The shuffle seed is the hex SHA-256 of this file.
Tags are low or high followed by the zero-based triple index, a dot and
the column name as in [the generator](wave239.py). The decoder sees only
the four anonymous lists and Alice's paired records. It never sees level
names or arrival times. The source still knows which entries go together.
The primary test uses the original forward convention. As controls repeat
with Bob's pairs reversed, with the prior 9.49 ppm stress, and with both.
No pooling. Any tied relevant ranks invalidate the corresponding encoder.

A message describes **one triple**. Its encoder sees only the two
permutations from the ranks of y midpoints to the ranks of the two
mixed lists. Lexicographic indices 0 through 5. Send the symbol at
the first index in (0,1,2,1,2,0). No direct access to x at this encoder.
An edge joins two input patterns whenever they permit different x to y
matchings on the same measured lists. A self-loop is a collision even
before compression. No larger alphabet can resolve it from these inputs.
The graph has at most 36 vertices. Levels supply constraints, not vertices.

**Prediction to try to break.** The frozen symbol separates every
rival pair on each new block, nominal forward. One monochromatic edge
falsifies this even if the actual message selects a unique answer.
Report guaranteed cases and realized decisions separately. Count signs
independently. Check all surviving assignments with an independent
elimination method. A lost true witness, wrong released decision or
failure of an independent reference is a calibration failure, never
a reason to remove the affected level.

### Alternatives and checks

Following Neon's suggestion, measure clique number and minimum alphabet
on the accumulated conflict graph at each level, starting with the old
14 edges. Record the first incompatible edge for the frozen encoder.
For a blind online control, reuse the old colors on old edge endpoints.
When a new vertex first participates, choose the least nonnegative
color consistent with already colored neighbors in the revealed graph,
visiting new vertices in lexicographic order. Never recolor. Later
edges between equal colors count as failures. Report their number even
if offline recoloring would suffice. A loop precludes proper coloring.
As a separate channel, compare one parity bit of the **direct** x to y
rank matching. This needs the link at acquisition and access to x.
Report the corresponding graph. All results are conditional on
correctly preserved messages.

For the cosine reference use the spectral centers alone, with the
[230 enclosure](even230.py) at radius 1e-7, cutoff 25, grid 23,
heights .607 and .677, 160-bit precision. Bound the coefficients at
1+i, 2+i, 4+3i, 3+2i and 4+7i (represented by 7+4i). Check both
conjugate contrast boxes against every axis and mixed reading.
As before this is conditional on a corresponding normalized even
companion, Hecke identities and the coefficient bounds. Sine fits
and the radius-68 angular truncation are numerical. No claim about
completeness, black-hole measurements or a physical noise law.

carrier: catalytic_tape
geometry: feasible catalogues of three rows with two split-prime coordinates
tape-native loop: restore signed observations from the frozen records and compare digests
repro: bash ../compass_cpu.sh verify239.py --check
hardware dependency: none
